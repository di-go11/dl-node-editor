#include "training/TrainingJob.hpp"
#include "training/ModelGraphCheck.hpp"

#include <memory>
#include <torch/torch.h>

// entities
#include "training/entities/domain_objects/TrainParam.hpp"
#include "training/entities/domain_objects/model_graph/ModelGraph.hpp"
#include "training/entities/domain_objects/model_graph/ModelGraphFingerprint.hpp"
#include "training/entities/domain_objects/DatasetSplit.hpp"
#include "training/entities/domain_objects/ProcessTimeSpan.hpp"

#include <stdexcept>

// infrastructure(具象クラス)
#include "training/infrastructure/torch_func/TorchOptimizerFactory.hpp"
#include "training/infrastructure/torch_func/TorchLossFactory.hpp"
#include "training/entities/domain_objects/LossClassSettings.hpp"
#include "training/infrastructure/torch_model/TorchModel.hpp"
#include "training/infrastructure/torch_model/TorchModelFactory.hpp"
#include "checkpoint/infrastructure/fs/CheckpointLocation.hpp"
#include "checkpoint/infrastructure/torch/CheckpointStore.hpp"
#include "checkpoint/infrastructure/torch/SnapshotStore.hpp"
#include "training/infrastructure/torch_model/stats/ModelStatsCollector.hpp"
#include "training/infrastructure/torch_model/CheckpointModelLoader.hpp"
#include "checkpoint/infrastructure/torch/CheckpointArchiveIO.hpp"
using checkpoint::infrastructure::libtorch::readCheckpointMeta;
using checkpoint::infrastructure::libtorch::readModelGraphFromCheckpoint;
#include "training/infrastructure/dataset/DatasetRepositoryFactory.hpp"
#include "training/infrastructure/dataset/PreFetchDatasetRepository.hpp"
#include "training/infrastructure/image/OpenCvImageDecoder.hpp"
#include "training/entities/image/LetterboxPolicy.hpp"
#include "training/infrastructure/dataset/DatasetLabelMap.hpp"
#include "training/infrastructure/torch_func/DeviceToTorch.hpp"
#include "training/infrastructure/dataset/TimedDatasetRepository.hpp"
#include "training/infrastructure/timer/CoutTimeReportWriter.hpp"
#include "training/infrastructure/torch_model/TorchModelEvaluator.hpp"
#include "training/infrastructure/torch_func/SeedApplier.hpp"

#include <filesystem>
#include <iostream>
#include <random>

// application(インターフェース)
#include "training/application/interfaces/parallel_process_fn/IParallelExecutor.hpp"

// adapters(インタフェース)
#include "training/adapters/interfaces/IModel.hpp"
#include "training/adapters/interfaces/IOptimizer.hpp"
#include "training/adapters/interfaces/ISeed.hpp"
#include "training/adapters/interfaces/ILearningRateScheduler.hpp"

// adapters/application(具象クラス)
#include "training/adapters/impl/TorchModelTrainer.hpp"
#include "training/adapters/impl/timer/BufferTimeRecorder.hpp"
#include "training/adapters/impl/timer/NullTimeRecorder.hpp"
#include "training/adapters/impl/lr_scheduler/LRSchedulerFactory.hpp"
#include "training/application/impl/TrainModelUsecase.hpp"
#include "training/application/impl/TrainingDatasets.hpp"
#include "training/application/impl/TrainingResumeState.hpp"
#include "training/application/impl/TrainingStopToken.hpp"
#include "training/application/interfaces/ITrainingProgressObserver.hpp"
#include "training/application/interfaces/ITrainingJobManager.hpp" // TrainingPreconditionError
#include "training/adapters/impl/timer/TimedImageDecoder.hpp"
#include "training/adapters/impl/parallel_process_fn/SequentialExecutor.hpp"
#include "training/adapters/impl/parallel_process_fn/ThreadExecutor.hpp"
#include "training/infrastructure/torch_func/precision/BF16Support.hpp"

namespace
{
    std::shared_ptr<ITimeRecorder> createTimeRecorder(bool enableTimeMeasurement)
    {
        if (enableTimeMeasurement)
        {
            auto timeReportWriter = std::make_shared<CoutTimeReportWriter>();
            return std::make_shared<BufferTimeRecorder>(timeReportWriter);
        }
        else
        {
            return std::make_shared<NullTimeRecorder>();
        }
    }

    std::shared_ptr<IParallelExecutor> createParallelExecutor(size_t threadCount)
    {
        if (threadCount == 1)
        {
            return std::make_shared<SequentialExecutor>();
        }
        else if (threadCount > 1)
        {
            return std::make_shared<ThreadExecutor>(threadCount);
        }
        else
        {
            throw std::runtime_error("Invalid threadCount value: " + std::to_string(threadCount));
        }
    }

    void requireModelId(const StartTrainingCommand &command)
    {
        if (command.modelId.empty())
        {
            throw std::invalid_argument("学習ジョブ: model_id が空です");
        }
    }

    // resume = true のときの再開元(<modelId>_last.pt)。ファイルがなければ TrainingPreconditionError。
    std::string requireResumeCheckpointPath(const TrainingRuntimeConfig &runtime, const StartTrainingCommand &command)
    {
        const std::string path = checkpointFilePath(runtime.checkpointOutputDirPath, command.modelId, CheckpointKind::Last);
        if (!std::filesystem::exists(path))
        {
            throw TrainingPreconditionError("resume が指定されましたが、再開用の checkpoint がありません: " + path);
        }
        return path;
    }

    // モデルのグラフがこのデータセットで学習できる形か(構造・各層の形・出力チャンネル数 = クラス数)を確かめ、
    // 問題があれば ModelGraphMismatchError(色表が読めなければ checkModelGraph が DatasetUnreadableError)。
    // 出力チャンネル数がクラス数と違うまま学習すると、CUDA の device-side assert でプロセスごと使えなくなるため、
    // 学習を始める前に止める。新規学習は Rust が ValidateModelGraph で先に確かめるので通常は起きない。
    // CLI からの学習、再開(Rust は確かめない)、確認の後にデータセットが差し替えられた場合のための確認
    // (docs/issues/2026-11-26/学習設定の検証をRustに集める.md の段階 4)。
    void requireTrainableGraph(const ModelGraph &graph, const StartTrainingCommand &command)
    {
        const std::vector<GraphValidationError> errors = checkModelGraph(graph, command.dataSpec, command.datasetPath);
        if (errors.empty())
        {
            return;
        }
        std::string message = "モデルのグラフがこのデータセットでは学習できません:";
        for (const GraphValidationError &error : errors)
        {
            message += "\n  - ";
            if (!error.nodeId.empty())
            {
                message += "ノード '" + error.nodeId + "'";
                if (!error.port.empty())
                {
                    message += " のポート '" + error.port + "'";
                }
                message += ": ";
            }
            message += error.message;
        }
        throw ModelGraphMismatchError(message);
    }

    // checkpoint がすでに指定エポック数まで学習済みなら TrainingPreconditionError。
    // そのまま進めると 1 エポックも回さずに Completed を返し、「学習した」と誤解されるため。
    // meta.epoch は「最後に完了したエポック」(0 始まり)なので、学習済みのエポック数は meta.epoch + 1。
    void requireEpochsRemaining(const CheckpointMeta &meta, unsigned int totalEpochs, const std::string &path)
    {
        const unsigned int completedEpochs = meta.epoch + 1u;
        if (completedEpochs >= totalEpochs)
        {
            throw TrainingPreconditionError(
                "checkpoint はすでに " + std::to_string(completedEpochs) + " エポック学習済みで、指定された合計エポック数(" +
                std::to_string(totalEpochs) + ")に達しています。続けるには epoch を増やしてください: " + path);
        }
    }

} // namespace

void checkTrainingJobPreconditions(const TrainingRuntimeConfig &runtime, const StartTrainingCommand &command)
{
    requireModelId(command);
    if (!command.resume)
    {
        // 新規学習: 依頼された構造で学習する
        if (command.modelGraph.has_value())
        {
            requireTrainableGraph(command.modelGraph->getGraph(), command);
        }
        return;
    }

    const std::string path = requireResumeCheckpointPath(runtime, command);
    CheckpointMeta meta;
    ModelGraph restoredGraph;
    try
    {
        // ここでは epoch と構造を見るだけなので、モデルは作らずにメタ情報とグラフだけ読む。
        torch::serialize::InputArchive archive;
        archive.load_from(path);
        meta = readCheckpointMeta(archive);
        restoredGraph = readModelGraphFromCheckpoint(archive);
    }
    catch (const std::exception &e)
    {
        throw TrainingPreconditionError("再開用の checkpoint を読めません: " + path + " (" + e.what() + ")");
    }
    requireEpochsRemaining(meta, command.epochSize, path);
    // 再開: 構造は checkpoint から復元するので、復元するグラフに対して確かめる
    requireTrainableGraph(restoredGraph, command);
}

TrainingStatus runTrainingJob(const TrainingRuntimeConfig &runtime,
                              const StartTrainingCommand &command,
                              const std::shared_ptr<ITrainingProgressObserver> &progressObserver,
                              const ISeed &seedApplier,
                              const TrainingStopToken *stopToken)
{
    // この学習パイプラインは画像セグメンテーション専用(評価器・データセットが対応していない)。
    const ImageSpec *imageSpec = std::get_if<ImageSpec>(&command.dataSpec);
    const SegmentationSpec *segmentationSpec = imageSpec ? std::get_if<SegmentationSpec>(&imageSpec->taskSpecs) : nullptr;
    if (segmentationSpec == nullptr)
    {
        throw std::runtime_error("runTrainingJob: 現在は画像セグメンテーション(training_task = Image, training_task_type = Segmentation)のみ対応しています");
    }
    // モデル構造は呼び出し側(CLI ならアーキテクチャ名から、gRPC ならリクエストから)が必ず埋める。
    if (!command.modelGraph.has_value())
    {
        throw std::runtime_error("runTrainingJob: command.modelGraph が設定されていません");
    }

    training::infrastructure::torch_func::ensureComputeDeviceAvailable(command.device);
    // デバイスが使えることを確かめてから、精度との組み合わせを確かめる(エラー文に GPU 名を出すため)
    training::infrastructure::torch_func::ensureFloatPrecisionSupported(command.device, command.floatPrecision);

    // TrainParamの設定
    auto param = std::make_shared<TrainParam>(command.epochSize, command.batchSize);

    // ParallelExecutorの生成。(現在は逐次処理のみだが、将来的に並列化する場合は追加する。)
    auto parallelExecutor = createParallelExecutor(runtime.imageLoadThreadCount);

    // ITimeRecorderの生成。(enableTimeMeasurement が false ならダミー実装)
    auto timeRecorder = createTimeRecorder(runtime.enableProcessTimeMeasurement);

    // データセットの形式の色表からクラス数を決める(モデル出力チャンネル数の単一の参照元)。
    // pascal_voc は VOC のカラーマップ(21 クラス)、original は labelmap.txt の行数。
    const ColorLabelMap labelMap = loadDatasetLabelMap(imageSpec->annotation, command.datasetPath);
    const int numClasses = static_cast<int>(labelMap.entryCount());
    std::cout << "numClasses = " << numClasses << std::endl;

    // ignore_index がクラス ID(0〜numClasses-1)と重なると、そのクラスの画素がすべて学習・評価から外れる。
    if (static_cast<int>(segmentationSpec->ignoreIndex) < numClasses)
    {
        throw std::runtime_error("runTrainingJob: ignore_index(" + std::to_string(segmentationSpec->ignoreIndex) +
                                 ")がクラス ID(0〜" + std::to_string(numClasses - 1) +
                                 ")と重なっています。クラス数以上の値(通常は 255)にしてください");
    }

    // 損失のクラスごとの値(重み・除外・α)の数と添字を、クラス数と照合する。
    // gRPC の経路では Rust が学習前の確認で同じ照合をしているが、CLI の経路や、確認のあとに色表が変わった場合に備える。
    if (const std::vector<std::string> lossErrors = lossClassCountErrors(command.loss, numClasses); !lossErrors.empty())
    {
        std::string message = "runTrainingJob: loss:";
        for (const std::string &e : lossErrors)
        {
            message += " " + e;
        }
        throw std::runtime_error(message);
    }

    // モデル / Optimizer の生成口。checkpoint からの再構築(CheckpointModelLoader)も
    // 同じ factory を使うため、cold start 側もここを通しておく。
    auto modelFactory = std::make_shared<TorchModelFactory>();
    auto optimizerFactory = std::make_shared<TorchOptimizerFactory>();
    auto lossFactory = std::make_shared<TorchLossFactory>();

    // ---- 再開元の決定 ----
    // resume フラグだけで決める。ファイルがあるかどうかで自動的に再開はしない
    // (resume = false なら、<modelId>_last.pt があっても読まずに最初から学習する)。
    // gRPC では checkTrainingJobPreconditions で確認済みだが、CLI からの呼び出しや、
    // 確認後にファイルが消された場合に備えて、ここでも同じ確認をする。
    requireModelId(command);
    const std::string resumePath = command.resume ? requireResumeCheckpointPath(runtime, command) : std::string{};

    if (command.seed.has_value())
    {
        seedApplier.apply(command.seed.value());
    }

    ModelGraph graph;
    std::shared_ptr<IModel> model;
    std::shared_ptr<IOptimizer> optimizer;
    std::vector<at::Tensor> params;
    TrainingResumeState resumeState; // 既定値 = cold start

    if (!resumePath.empty())
    {
        // 再開: checkpoint から構造ごと組み直す。保存時と同じ ModelGraph を
        // ここで手組みする必要はない(CheckpointModelLoader が構造を復元する)。
        std::cout << "resume from: " << resumePath << std::endl;

        CheckpointModelLoader loader(modelFactory, optimizerFactory);
        RestoredCheckpoint restored = loader.load(resumePath, command.optimizer, command.device, command.floatPrecision);
        requireEpochsRemaining(restored.meta, command.epochSize, resumePath);

        graph = restored.graph;
        model = restored.model;
        optimizer = restored.optimizer;
        params = restored.parameters;

        // meta.epoch は「最後に完了したエポック」なので次はその翌エポックから。
        resumeState.startEpoch = restored.meta.epoch + 1u;
        resumeState.initialBest = restored.meta.bestMetric;
        resumeState.hasInitialBest = true;

        // 復元した構造が今回依頼された構造(command.modelGraph)と食い違っていないか確認する。
        // 不一致でも学習自体は走ってしまうが、意図しない checkpoint の可能性があるため警告する。
        if (modelGraphFingerprint(graph) != modelGraphFingerprint(command.modelGraph->getGraph()))
        {
            std::cerr << "[warn] checkpoint のモデル構造が、今回指定されたモデル構造"
                         "(numClasses="
                      << numClasses << ")と異なります。"
                                       "意図した checkpoint か確認してください。"
                      << std::endl;
        }
    }
    else
    {
        // cold start: 依頼された構造から、モデル・Optimizer を作る。
        graph = command.modelGraph->getGraph();
        model = modelFactory->create(*command.modelGraph, command.device, command.floatPrecision);
        params = model->parameters();
        optimizer = optimizerFactory->create(params, command.optimizer);
    }

    // 実際に学習する構造(再開なら checkpoint から復元したもの)を、損失の計算(CUDA でラベルを使う処理)より前に確かめる。
    // gRPC では checkTrainingJobPreconditions で確認済みだが、CLI からの呼び出しや、確認後にデータセットが
    // 差し替えられた場合に備えて、ここでも同じ確認をする。
    requireTrainableGraph(graph, command);

    // ignoreIndex はマスクの Letterbox 余白を埋める値。損失(MseLoss を除く)と評価(mIoU/accuracy)の
    // 双方でこの値のピクセルを無視する。評価器と DatasetRepositoryFactory も同じ SegmentationSpec から読む。
    auto loss = lossFactory->create(command.loss, numClasses, segmentationSpec->ignoreIndex);

    // Dataset は学習率スケジューラーより先に作る(スケジューラーの総ステップ数に train の 1 エポックのバッチ数が要るため)。
    auto decoder = std::make_shared<OpenCvImageDecoder>();
    auto timedDecoder = std::make_shared<TimedImageDecoder>(decoder, timeRecorder, "image.decode");

    // Datasetの作成
    // 入力サイズ・ignoreIndex は command.dataSpec から Factory が読む。アスペクト比の扱いだけここで決める。
    DatasetSplit trainsplit = DatasetSplit::Train;
    DatasetSplit valsplit = DatasetSplit::Validation;
    // train のシャッフル順とデータ拡張の乱数の基準。未指定なら毎回変える。
    // 決めた値をログに出し、seed 未指定の学習も後から同じ条件で再実行できるようにする。
    const uint64_t dataSeed = command.seed.value_or(std::random_device{}());
    std::cout << "data seed = " << dataSeed << std::endl;
    auto datasetRepository = std::make_shared<DatasetRepositoryFactory>(timedDecoder, LetterboxPolicy{}, param, timeRecorder, parallelExecutor, dataSeed);

    // Decorator で包み、次バッチの読み込みを学習と並行して行う。
    // さらに PreFetch の内側と外側を TimedDatasetRepository で包み、処理時間を計測する。
    //   *.produce: ワーカースレッドが 1 バッチを作るのにかかった時間(PreFetch の内側)
    //   *.wait   : 学習ループがバッチの到着を待った時間(PreFetch の外側。待ちは主に hasNext で発生する)
    auto trainInner = datasetRepository->create(command.dataSpec, command.datasetPath, trainsplit);
    auto trainProduce = std::make_shared<TimedDatasetRepository>(trainInner, timeRecorder, "train.produce");
    auto trainPrefetch = std::make_shared<PreFetchDatasetRepository>(trainProduce);
    auto trainDataset = std::make_shared<TimedDatasetRepository>(trainPrefetch, timeRecorder, "train.wait");

    auto validationInner = datasetRepository->create(command.dataSpec, command.datasetPath, valsplit);
    auto validationProduce = std::make_shared<TimedDatasetRepository>(validationInner, timeRecorder, "val.produce");
    auto validationPrefetch = std::make_shared<PreFetchDatasetRepository>(validationProduce);
    auto validationDataset = std::make_shared<TimedDatasetRepository>(validationPrefetch, timeRecorder, "val.wait");

    // 学習率スケジューラー。未指定なら None(nullptr が返り、学習率は Optimizer の設定値のまま)。
    // config はエポック単位で、ステップ単位への換算は Factory が train のバッチ数を使って行う。
    // 基準の学習率は Optimizer の設定値を使う(学習率の指定箇所は OptimizerConfig だけ)。
    auto lrScheduler = createLRScheduler(command.lrScheduler,
                                         command.optimizer.learningRate,
                                         command.epochSize,
                                         trainDataset->batchCount());

    // 層ごとの統計の集計。distance_from_init の基準(初期の重み)は、新規の学習なら今の重み、
    // 再開なら初期の重みのスナップショット(e00000.pt)。スナップショットがなければ基準なし(null になる)。
    std::optional<std::vector<at::Tensor>> initialParameters;
    if (resumePath.empty())
    {
        initialParameters = ModelStatsCollector::captureParameters(*model);
    }
    else
    {
        initialParameters = checkpoint::infrastructure::libtorch::readSnapshotParameters(
            snapshotFilePath(runtime.checkpointOutputDirPath, command.modelId, 0u));
        if (!initialParameters.has_value())
        {
            std::cout << "初期の重みのスナップショットがないため、distance_from_init / cosine_to_init は記録しません" << std::endl;
        }
    }
    auto statsCollector = std::make_shared<ModelStatsCollector>(model, std::move(initialParameters));

    auto trainer = std::make_shared<TorchModelTrainer>(model, loss, optimizer, lrScheduler, statsCollector);
    auto evaluator = std::make_shared<TorchModelEvaluator>(*model, *loss, numClasses, imageSpec->taskSpecs);
    auto checkpointStore = std::make_shared<checkpoint::infrastructure::libtorch::CheckpointStore>(model, optimizer, runtime.checkpointOutputDirPath, command.modelId, graph);

    auto snapshotStore = std::make_shared<checkpoint::infrastructure::libtorch::SnapshotStore>(model, runtime.checkpointOutputDirPath, command.modelId, graph);

    TrainModelUsecase usecase(param, command.saveLastEvery, trainer, evaluator, checkpointStore, progressObserver,
                              snapshotStore, command.snapshot);

    TrainingDatasets datasets;
    datasets.trainDataset = trainDataset;
    datasets.validationDataset = validationDataset;

    return usecase.execute(datasets, resumeState, stopToken);
}
