#include "training/WeightAnalysisJob.hpp"

#include "checkpoint/entities/ModelId.hpp"
#include "checkpoint/infrastructure/fs/CheckpointLocation.hpp"
#include "checkpoint/infrastructure/torch/CheckpointArchiveIO.hpp"
#include "checkpoint/infrastructure/torch/SnapshotStore.hpp"
#include "training/adapters/impl/BatchTensorConverter.hpp"
#include "training/adapters/impl/parallel_process_fn/SequentialExecutor.hpp"
#include "training/adapters/impl/timer/NullTimeRecorder.hpp"
#include "training/adapters/interfaces/ILoss.hpp"
#include "training/adapters/interfaces/IModel.hpp"
#include "training/application/interfaces/IDatasetRepository.hpp"
#include "training/entities/domain_objects/DatasetSplit.hpp"
#include "training/entities/domain_objects/TrainParam.hpp"
#include "training/entities/domain_objects/TrainingBatch.hpp"
#include "training/entities/domain_objects/model_graph/dag/GraphValidation.hpp"
#include "training/entities/image/LetterboxPolicy.hpp"
#include "training/infrastructure/analysis/WeightSpace.hpp"
#include "training/infrastructure/dataset/DatasetLabelMap.hpp"
#include "training/infrastructure/dataset/DatasetRepositoryFactory.hpp"
#include "training/infrastructure/image/OpenCvImageDecoder.hpp"
#include "training/infrastructure/torch_func/DeviceToTorch.hpp"
#include "training/infrastructure/torch_func/TorchLossFactory.hpp"
#include "training/infrastructure/torch_model/TorchCheckpointArchive.hpp"
#include "training/infrastructure/torch_model/TorchModelFactory.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <regex>

namespace analysis = training::infrastructure::analysis;
using checkpoint::infrastructure::libtorch::readModelGraphFromCheckpoint;
using checkpoint::infrastructure::libtorch::readSnapshotParameters;

namespace
{
    // スナップショットを読み、構造からモデルを作って重みを入れる
    std::shared_ptr<IModel> loadSnapshotModel(const std::string &path, const ComputeDevice &device)
    {
        torch::serialize::InputArchive archive;
        archive.load_from(path);
        const ModelGraph graph = readModelGraphFromCheckpoint(archive);
        TorchModelFactory factory;
        std::shared_ptr<IModel> model = factory.create(ValidatedModelGraph::create(graph), device, FloatPrecision::FP32);
        torch::serialize::InputArchive modelArchive;
        archive.read("model", modelArchive);
        TorchCheckpointReader reader(modelArchive);
        model->readFrom(reader);
        return model;
    }

    // 対象のパラメータの添字(parameters() の並び)。nodeId が空ならすべて
    std::vector<std::size_t> targetIndices(const IModel &model, const std::string &nodeId)
    {
        std::vector<std::size_t> indices;
        if (nodeId.empty())
        {
            for (std::size_t i = 0; i < model.parameters().size(); ++i)
            {
                indices.push_back(i);
            }
            return indices;
        }
        for (const NodeTensorLayout &layout : model.nodeTensorLayout())
        {
            if (layout.nodeId == nodeId)
            {
                for (std::size_t j = 0; j < layout.parameterNames.size(); ++j)
                {
                    indices.push_back(layout.parameterOffset + j);
                }
            }
        }
        if (indices.empty())
        {
            throw WeightAnalysisPreconditionError("ノード " + nodeId + " は学習するパラメータを持っていません");
        }
        return indices;
    }

    std::uint64_t elementCount(const std::vector<at::Tensor> &tensors)
    {
        std::uint64_t count = 0;
        for (const at::Tensor &t : tensors)
        {
            count += static_cast<std::uint64_t>(t.numel());
        }
        return count;
    }

    struct SnapshotSet
    {
        std::vector<unsigned int> epochs;
        std::size_t centerIndex = 0;
        std::shared_ptr<IModel> centerModel; // CPU に置いた中心のモデル(構造と対象の添字を知るため)
        std::vector<std::size_t> indices;
        std::vector<std::vector<at::Tensor>> parameters; // [スナップショット][対象のテンソル]
    };

    SnapshotSet loadSnapshots(const std::string &checkpointDir, const WeightAnalysisTarget &target)
    {
        if (!isValidModelId(target.modelId))
        {
            throw std::invalid_argument("model_id が正しくありません: " + target.modelId);
        }
        SnapshotSet set;
        set.epochs = listSnapshotEpochs(checkpointDir, target.modelId);
        if (set.epochs.empty())
        {
            throw WeightAnalysisPreconditionError("このモデルには重みのスナップショットがありません");
        }
        const unsigned int center = target.centerEpoch.value_or(set.epochs.back());
        const auto found = std::find(set.epochs.begin(), set.epochs.end(), center);
        if (found == set.epochs.end())
        {
            throw WeightAnalysisPreconditionError("エポック " + std::to_string(center) + " のスナップショットはありません");
        }
        set.centerIndex = static_cast<std::size_t>(found - set.epochs.begin());

        set.centerModel = loadSnapshotModel(snapshotFilePath(checkpointDir, target.modelId, center), ComputeDevice{ComputeDeviceType::Cpu, 0});
        set.indices = targetIndices(*set.centerModel, target.nodeId);
        const std::size_t parameterCount = set.centerModel->parameters().size();

        for (const unsigned int epoch : set.epochs)
        {
            const auto params = readSnapshotParameters(snapshotFilePath(checkpointDir, target.modelId, epoch));
            if (!params.has_value() || params->size() != parameterCount)
            {
                throw WeightAnalysisPreconditionError("エポック " + std::to_string(epoch) +
                                                      " のスナップショットを読めないか、モデルの構造が違います");
            }
            std::vector<at::Tensor> selected;
            for (const std::size_t i : set.indices)
            {
                selected.push_back((*params)[i]);
            }
            set.parameters.push_back(std::move(selected));
        }
        return set;
    }

    // 主成分の座標から、軌跡の点を作る(足りない次元は 0)
    std::vector<TrajectoryPoint> trajectoryOf(const SnapshotSet &set, const analysis::PrincipalDirections &pca)
    {
        std::vector<TrajectoryPoint> points;
        for (std::size_t k = 0; k < set.epochs.size(); ++k)
        {
            const std::vector<double> &c = pca.coordinates[k];
            TrajectoryPoint p;
            p.epoch = set.epochs[k];
            p.x = c.size() > 0 ? c[0] : 0.0;
            p.y = c.size() > 1 ? c[1] : 0.0;
            p.z = c.size() > 2 ? c[2] : 0.0;
            points.push_back(p);
        }
        return points;
    }

    std::vector<double> gridOf(unsigned int size, double halfWidth)
    {
        std::vector<double> values;
        const double step = size > 1 ? 2.0 * halfWidth / static_cast<double>(size - 1) : 0.0;
        for (unsigned int i = 0; i < size; ++i)
        {
            values.push_back(-halfWidth + step * static_cast<double>(i));
        }
        return values;
    }
}

std::vector<unsigned int> listSnapshotEpochs(const std::string &checkpointDir, const std::string &modelId)
{
    std::vector<unsigned int> epochs;
    const std::filesystem::path dir(snapshotDirPath(checkpointDir, modelId));
    std::error_code error;
    if (!std::filesystem::is_directory(dir, error))
    {
        return epochs;
    }
    static const std::regex pattern("^e([0-9]{5,})\\.pt$");
    for (const auto &entry : std::filesystem::directory_iterator(dir, error))
    {
        std::smatch match;
        const std::string name = entry.path().filename().string();
        if (entry.is_regular_file() && std::regex_match(name, match, pattern))
        {
            epochs.push_back(static_cast<unsigned int>(std::stoul(match[1].str())));
        }
    }
    std::sort(epochs.begin(), epochs.end());
    return epochs;
}

WeightTrajectory computeWeightTrajectory(const std::string &checkpointDir, const WeightAnalysisTarget &target)
{
    const SnapshotSet set = loadSnapshots(checkpointDir, target);
    const analysis::PrincipalDirections pca = analysis::principalDirections(set.parameters, set.centerIndex, 3);

    WeightTrajectory trajectory;
    trajectory.centerEpoch = set.epochs[set.centerIndex];
    trajectory.parameterCount = elementCount(set.parameters[set.centerIndex]);
    trajectory.points = trajectoryOf(set, pca);
    trajectory.explainedVarianceRatio = pca.explainedVarianceRatio;
    return trajectory;
}

LossLandscape computeLossLandscape(const TrainingRuntimeConfig & /*runtime*/, const std::string &checkpointDir,
                                   const StartTrainingCommand &command, const WeightAnalysisTarget &target,
                                   const LossLandscapeOptions &options)
{
    if (options.gridSize < 3 || options.gridSize > 41 || options.gridSize % 2 == 0)
    {
        throw std::invalid_argument("grid_size は 3〜41 の奇数にしてください");
    }
    if (options.batchCount < 1 || options.batchCount > 32)
    {
        throw std::invalid_argument("batch_count は 1〜32 にしてください");
    }
    if (!(options.rangeScale > 0.0) || options.rangeScale > 10.0)
    {
        throw std::invalid_argument("range_scale は 0 より大きく 10 以下にしてください");
    }
    const ImageSpec *imageSpec = std::get_if<ImageSpec>(&command.dataSpec);
    const SegmentationSpec *segmentationSpec = imageSpec ? std::get_if<SegmentationSpec>(&imageSpec->taskSpecs) : nullptr;
    if (segmentationSpec == nullptr)
    {
        throw std::invalid_argument("損失ランドスケープは、画像セグメンテーションの学習にだけ対応しています");
    }
    training::infrastructure::torch_func::ensureComputeDeviceAvailable(command.device);

    SnapshotSet set = loadSnapshots(checkpointDir, target);
    const unsigned int centerEpoch = set.epochs[set.centerIndex];

    LossLandscape landscape;
    landscape.centerEpoch = centerEpoch;
    landscape.parameterCount = elementCount(set.parameters[set.centerIndex]);

    // 方向: 軌跡の主成分 1・2。2 つそろわなければ、フィルタごとに大きさをそろえた乱数の方向
    std::vector<at::Tensor> d1, d2;
    double halfX = 0.0, halfY = 0.0;
    const analysis::PrincipalDirections pca = analysis::principalDirections(set.parameters, set.centerIndex, 2);
    if (pca.directions.size() >= 2)
    {
        landscape.directionKind = LandscapeDirectionKind::Pca;
        d1 = pca.directions[0];
        d2 = pca.directions[1];
        for (const std::vector<double> &c : pca.coordinates)
        {
            halfX = std::max(halfX, std::abs(c[0]));
            halfY = std::max(halfY, std::abs(c[1]));
        }
        halfX *= options.rangeScale;
        halfY *= options.rangeScale;
        landscape.trajectory = trajectoryOf(set, pca);
        landscape.explainedVarianceRatio = pca.explainedVarianceRatio;
    }
    else
    {
        landscape.directionKind = LandscapeDirectionKind::Random;
        const bool includeVectors = !target.nodeId.empty(); // BN などの 1 次元のパラメータだけのノードでも動かす
        d1 = analysis::filterNormalizedDirection(set.parameters[set.centerIndex], 1, includeVectors);
        d2 = analysis::filterNormalizedDirection(set.parameters[set.centerIndex], 2, includeVectors);
        // 乱数の方向の長さは中心の重みと同じなので、±0.4 × range_scale(既定で ±0.5)にとどめる
        halfX = halfY = 0.4 * options.rangeScale;
    }
    if (!(halfX > 0.0) || !(halfY > 0.0))
    {
        throw WeightAnalysisPreconditionError("スナップショットの重みがすべて同じで、方向を決められません");
    }
    set.parameters.clear(); // 方向を作ったら要らない(メモリを空ける)
    landscape.xs = gridOf(options.gridSize, halfX);
    landscape.ys = gridOf(options.gridSize, halfY);

    // 中心のモデルを学習と同じ device に作り直す
    const std::shared_ptr<IModel> model =
        loadSnapshotModel(snapshotFilePath(checkpointDir, target.modelId, centerEpoch), command.device);
    set.centerModel.reset();

    // loss とクラス数は学習と同じ決め方
    const ColorLabelMap labelMap = loadDatasetLabelMap(imageSpec->annotation, command.datasetPath);
    const int numClasses = static_cast<int>(labelMap.entryCount());
    TorchLossFactory lossFactory;
    const std::shared_ptr<ILoss> loss = lossFactory.create(command.loss, numClasses, segmentationSpec->ignoreIndex);

    // 検証データの先頭の batch_count バッチを device に置いておく(どの格子の点でも同じデータで比べる)
    auto param = std::make_shared<TrainParam>(1, command.batchSize);
    DatasetRepositoryFactory datasetFactory(std::make_shared<OpenCvImageDecoder>(), LetterboxPolicy{}, param,
                                            std::make_shared<NullTimeRecorder>(), std::make_shared<SequentialExecutor>(), 0);
    const std::shared_ptr<IDatasetRepository> validation =
        datasetFactory.create(command.dataSpec, command.datasetPath, DatasetSplit::Validation);
    const torch::Device device = training::infrastructure::torch_func::deviceToTorch(command.device);
    BatchTensorConverter converter;
    std::vector<analysis::LandscapeBatch> batches;
    validation->reset();
    while (validation->hasNext() && batches.size() < options.batchCount)
    {
        const TrainingBatch batch = validation->getNextBatch();
        batches.push_back({converter.convert(batch.input).to(device), converter.convertTarget(batch.target).to(device)});
    }
    if (batches.empty())
    {
        throw WeightAnalysisPreconditionError("検証データがありません");
    }

    analysis::evaluateLandscape(*model, *loss, batches, set.indices, d1, d2, landscape);
    return landscape;
}
