// 重みのスナップショットのテスト。
// docs/issues/2026-12-16/層ごとの勾配ノルムと重みのノルムの記録.md の (D)。
//   - SnapshotSchedule: 保存するエポックの決め方
//   - SnapshotStore: 書いたファイルを TorchModel::readFrom で読める(fp32 / fp16)、ディスクの空きの確認
//   - TrainModelUsecase: 初期の重み・固定のエポック・best のスナップショットを保存し、報告に載せる
//
// 生成される .pt は SNAPSHOT_TEST_DIR(CMake から絶対パスで注入)に書き出し、テスト終了時に削除する。

#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "checkpoint/infrastructure/fs/CheckpointLocation.hpp"
#include "checkpoint/infrastructure/torch/SnapshotStore.hpp"
#include "training/application/impl/SnapshotSchedule.hpp"
#include "training/application/impl/TrainModelUsecase.hpp"
#include "training/application/impl/TrainingDatasets.hpp"
#include "training/application/impl/TrainingResumeState.hpp"
#include "training/application/interfaces/ICheckpointStore.hpp"
#include "training/application/interfaces/IDatasetRepository.hpp"
#include "training/application/interfaces/IModelEvaluator.hpp"
#include "training/application/interfaces/IModelTrainer.hpp"
#include "training/application/interfaces/ISnapshotStore.hpp"
#include "training/application/interfaces/ITrainingProgressObserver.hpp"
#include "training/entities/domain_objects/EpochReport.hpp"
#include "training/entities/domain_objects/TrainParam.hpp"
#include "training/entities/domain_objects/TrainingBatch.hpp"
#include "training/entities/domain_objects/metrics/EpochMetrics.hpp"
#include "training/entities/domain_objects/model_graph/dag/GraphValidation.hpp"
#include "training/entities/domain_objects/model_graph/dag/ModelGraphBuilder.hpp"
#include "training/entities/domain_objects/model_graph/layers/BatchNormSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/Conv2DSpec.hpp"
#include "training/entities/domain_objects/model_graph/NodeSpec.hpp"
#include "training/infrastructure/torch_func/TorchLayerBuilder.hpp"
#include "training/infrastructure/torch_model/TorchCheckpointArchive.hpp"
#include "training/infrastructure/torch_model/TorchModel.hpp"

#ifndef SNAPSHOT_TEST_DIR
#define SNAPSHOT_TEST_DIR "snapshot_test_tmp"
#endif

using checkpoint::infrastructure::libtorch::readSnapshotParameters;
using checkpoint::infrastructure::libtorch::SnapshotStore;

namespace
{
const ComputeDevice kCpu{ComputeDeviceType::Cpu, 0};

int failureCount = 0;

void check(bool condition, const std::string &message)
{
    std::cout << (condition ? "[PASS] " : "[FAIL] ") << message << std::endl;
    if (!condition)
    {
        ++failureCount;
    }
}

// ---------- SnapshotSchedule ----------

std::vector<unsigned int> fixedEpochs(const SnapshotConfig &config, unsigned int total)
{
    SnapshotSchedule schedule(config, total);
    std::vector<unsigned int> epochs;
    for (unsigned int e = 1; e <= total; ++e)
    {
        if (schedule.afterEpoch(e, false).any())
        {
            epochs.push_back(e);
        }
    }
    return epochs;
}

// ---------- SnapshotStore ----------

ModelGraph makeGraph()
{
    ModelGraphBuilder graph;
    Conv2DSpec conv;
    conv.inChannels = 3;
    conv.outChannels = 4;
    conv.kernelSize = 3;
    conv.padding = 1;
    graph.add(NodeSpec{conv});
    BatchNormSpec bn;
    bn.numFeatures = 4;
    graph.add(NodeSpec{bn});
    return graph.build();
}

std::shared_ptr<TorchModel> makeModel(const ModelGraph &graph)
{
    TorchLayerBuilder builder;
    return std::make_shared<TorchModel>(ValidatedModelGraph::create(graph), builder, kCpu, FloatPrecision::FP32);
}

void readModelFrom(TorchModel &model, const std::string &path)
{
    torch::serialize::InputArchive archive;
    archive.load_from(path);
    torch::serialize::InputArchive modelArchive;
    archive.read("model", modelArchive);
    TorchCheckpointReader reader(modelArchive);
    model.readFrom(reader);
}

bool allClose(const std::vector<at::Tensor> &a, const std::vector<at::Tensor> &b, double tol)
{
    if (a.size() != b.size())
    {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        if (!torch::allclose(a[i].to(torch::kFloat64), b[i].to(torch::kFloat64), tol, tol))
        {
            return false;
        }
    }
    return true;
}

// ---------- TrainModelUsecase ----------

class FakeCheckpointStore : public ICheckpointStore
{
public:
    void saveBest(const CheckpointMeta &) override {}
    void saveLast(const CheckpointMeta &) override {}
    CheckpointMeta loadBest() override { return {}; }
    CheckpointMeta loadLast() override { return {}; }
    CheckpointMeta loadFrom(const std::string &) override { return {}; }
};

class FakeDataset : public IDatasetRepository
{
public:
    void reset() override {}
    bool hasNext() const override { return false; }
    TrainingBatch getNextBatch() override { return {}; }
    std::size_t batchCount() const override { return 0; }
};

class FakeTrainer : public IModelTrainer
{
public:
    EpochMetrics trainOneEpoch(IDatasetRepository &, unsigned int) override
    {
        EpochMetrics m{};
        m.loss = 1.0;
        return m;
    }
    double learningRate() const override { return 1e-3; }
    std::optional<ModelStatsReport> modelStats() const override
    {
        ModelStatsReport r;
        r.gradNormMean = 0.5;
        return r;
    }
};

class FakeEvaluator : public IModelEvaluator
{
public:
    explicit FakeEvaluator(std::vector<double> mious) : _mious(std::move(mious)) {}
    EpochMetrics evaluate(IDatasetRepository &) override
    {
        SegmentationMetricsConfig seg{};
        seg.meanIoU = _mious.at(_index++);
        EpochMetrics m{};
        m.loss = 0.5;
        m.taskMetrics = seg;
        return m;
    }

private:
    std::vector<double> _mious;
    std::size_t _index = 0;
};

class FakeProgressObserver : public ITrainingProgressObserver
{
public:
    std::vector<EpochReport> reports;
    void onEpochCompleted(const EpochReport &report) override { reports.push_back(report); }
    void onFinished(TrainingStatus, const std::string &) override {}
};

class FakeSnapshotStore : public ISnapshotStore
{
public:
    std::vector<std::pair<unsigned int, SnapshotPrecision>> saved;
    bool full = false; // true ならディスクの空きが足りないふりをする

    std::optional<std::uint64_t> save(unsigned int epoch, SnapshotPrecision precision) override
    {
        if (full)
        {
            return std::nullopt;
        }
        saved.emplace_back(epoch, precision);
        return 1000u + epoch;
    }
};

struct UsecaseRun
{
    std::shared_ptr<FakeSnapshotStore> store;
    std::shared_ptr<FakeProgressObserver> observer;
};

UsecaseRun runUsecase(const std::vector<double> &mious, unsigned int totalEpochs, const SnapshotConfig &config,
                      const TrainingResumeState &resume = {}, bool full = false)
{
    UsecaseRun run;
    run.store = std::make_shared<FakeSnapshotStore>();
    run.store->full = full;
    run.observer = std::make_shared<FakeProgressObserver>();
    TrainModelUsecase usecase(std::make_shared<TrainParam>(totalEpochs, 1u), 0u, std::make_shared<FakeTrainer>(),
                              std::make_shared<FakeEvaluator>(mious), std::make_shared<FakeCheckpointStore>(), run.observer,
                              run.store, config);
    TrainingDatasets datasets;
    datasets.trainDataset = std::make_shared<FakeDataset>();
    datasets.validationDataset = std::make_shared<FakeDataset>();
    usecase.execute(datasets, resume);
    return run;
}

std::vector<unsigned int> savedEpochs(const FakeSnapshotStore &store)
{
    std::vector<unsigned int> epochs;
    for (const auto &[epoch, precision] : store.saved)
    {
        epochs.push_back(epoch);
    }
    return epochs;
}
} // namespace

int main()
{
    torch::manual_seed(0);

    // ---------- SnapshotSchedule ----------
    {
        SnapshotConfig fixed; // 既定 = Fixed
        check(fixedEpochs(fixed, 20) == std::vector<unsigned int>{1, 2, 4, 8, 16, 20},
              "Fixed: 2 の累乗と最終エポック(20 エポック)");
        check(fixedEpochs(fixed, 16) == std::vector<unsigned int>{1, 2, 4, 8, 16}, "Fixed: 最終が 2 の累乗なら重複しない");
        check(SnapshotSchedule(fixed, 20).atStart().isInit, "Fixed: 学習開始前は初期の重み");

        SnapshotConfig none;
        none.policy = SnapshotPolicy::None;
        check(fixedEpochs(none, 20).empty() && !SnapshotSchedule(none, 20).atStart().any(), "None: 何も保存しない");

        SnapshotConfig best;
        best.policy = SnapshotPolicy::FixedAndBest;
        best.bestMinInterval = 5;
        SnapshotSchedule schedule(best, 100);
        check(schedule.afterEpoch(3, true).isBest, "FixedAndBest: 最初の best の更新は保存する");
        schedule.markBestSaved(3);
        check(!schedule.afterEpoch(5, true).isBest, "FixedAndBest: 前の best から 5 エポック未満なら保存しない");
        check(schedule.afterEpoch(8, true).isBest, "FixedAndBest: 5 エポック以上空けば保存する");
        check(!schedule.afterEpoch(9, false).isBest, "FixedAndBest: best が更新されなければ保存しない");
        const SnapshotReasons both = schedule.afterEpoch(16, true);
        check(both.isBest && both.isFixed, "FixedAndBest: 固定でも best でもあるエポックは両方の印");

        SnapshotConfig everyBest = best;
        everyBest.bestMinInterval = 0;
        SnapshotSchedule every(everyBest, 100);
        every.markBestSaved(3);
        check(every.afterEpoch(3, true).isBest, "FixedAndBest: 間隔 0 なら毎回保存する");
    }

    const std::filesystem::path dir = SNAPSHOT_TEST_DIR;
    std::filesystem::remove_all(dir);

    // ---------- SnapshotStore ----------
    {
        const ModelGraph graph = makeGraph();
        auto model = makeModel(graph);
        // BN の統計量を初期値から動かす
        model->setTrain();
        model->forward(torch::randn({2, 3, 4, 4}) * 2.0 + 1.0);

        SnapshotStore store(model, dir.string(), "snap", graph, /*minFreeBytes=*/0);

        const std::optional<std::uint64_t> fp32Bytes = store.save(4, SnapshotPrecision::FP32);
        const std::string fp32Path = snapshotFilePath(dir.string(), "snap", 4);
        check(fp32Bytes.has_value() && std::filesystem::exists(fp32Path) && *fp32Bytes == std::filesystem::file_size(fp32Path),
              "fp32: e00004.pt を書き、ファイルの大きさを返す");
        check(fp32Path.find("snapshots") != std::string::npos && fp32Path.find("e00004.pt") != std::string::npos,
              "置き場所は <outputDir>/snapshots/<modelId>/e<5 桁>.pt");

        auto restored = makeModel(graph);
        readModelFrom(*restored, fp32Path);
        check(allClose(restored->parameters(), model->parameters(), 0.0) && allClose(restored->buffers(), model->buffers(), 0.0),
              "fp32: TorchModel::readFrom で読むと、パラメータと BN の統計量が一致する");

        const std::optional<std::uint64_t> fp16Bytes = store.save(8, SnapshotPrecision::FP16);
        check(fp16Bytes.has_value() && *fp16Bytes < *fp32Bytes, "fp16: fp32 より小さい");
        auto restored16 = makeModel(graph);
        readModelFrom(*restored16, snapshotFilePath(dir.string(), "snap", 8));
        check(allClose(restored16->parameters(), model->parameters(), 1e-2) &&
                  restored16->parameters().front().scalar_type() == torch::kFloat32,
              "fp16: 読むと fp32 に戻り、値は fp16 の精度で一致する");

        const std::optional<std::vector<at::Tensor>> params = readSnapshotParameters(fp32Path);
        check(params.has_value() && allClose(*params, model->parameters(), 0.0), "readSnapshotParameters: パラメータを読める");
        check(!readSnapshotParameters((dir / "missing.pt").string()).has_value(), "readSnapshotParameters: ファイルがなければ nullopt");

        SnapshotStore fullStore(model, dir.string(), "full", graph, /*minFreeBytes=*/~0ull / 2);
        check(!fullStore.save(1, SnapshotPrecision::FP32).has_value() &&
                  !std::filesystem::exists(snapshotFilePath(dir.string(), "full", 1)),
              "ディスクの空きが足りなければ書かずに nullopt");
    }

    // ---------- TrainModelUsecase ----------
    {
        SnapshotConfig fixed;
        fixed.precision = SnapshotPrecision::FP16;
        const UsecaseRun run = runUsecase({0.1, 0.2, 0.3, 0.4, 0.5}, 5u, fixed);
        check(savedEpochs(*run.store) == std::vector<unsigned int>{0, 1, 2, 4, 5}, "usecase Fixed: 0・1・2・4・最終(5)を保存する");
        check(!run.store->saved.empty() && run.store->saved.front().second == SnapshotPrecision::FP32 &&
                  run.store->saved.back().second == SnapshotPrecision::FP16,
              "usecase: 初期の重みは fp16 の指定でも fp32、ほかは指定の精度");
        const auto &reports = run.observer->reports;
        check(reports.size() == 5u && reports[0].snapshots.size() == 2u && reports[0].snapshots[0].epoch == 0u &&
                  reports[0].snapshots[0].isInit && reports[0].snapshots[1].epoch == 1u && reports[0].snapshots[1].isFixed,
              "usecase: 最初のエポックの報告に、初期の重み(0)と 1 エポック目が載る");
        check(reports.size() == 5u && reports[2].snapshots.empty() && reports[3].snapshots.size() == 1u &&
                  reports[3].snapshots[0].bytes == 1004u,
              "usecase: 保存しなかったエポックの報告は空、保存したエポックは大きさつき");
        check(reports.size() == 5u && reports[0].modelStats.has_value() && reports[0].modelStats->gradNormMean == 0.5,
              "usecase: 学習器の層ごとの統計が報告に載る");
    }
    {
        SnapshotConfig best;
        best.policy = SnapshotPolicy::FixedAndBest;
        best.bestMinInterval = 2;
        // best の更新: 1, 2, 3, 6(4・5 は悪化)、7
        const UsecaseRun run = runUsecase({0.1, 0.2, 0.3, 0.1, 0.1, 0.4, 0.5}, 7u, best);
        // 固定: 0, 1, 2, 4, 7。best: 1(保存), 2(間隔 1 < 2 で保存しない), 3(間隔 2 で保存), 6(保存), 7(間隔 1)
        check(savedEpochs(*run.store) == std::vector<unsigned int>{0, 1, 2, 3, 4, 6, 7}, "usecase FixedAndBest: 固定と、間引いた best");
        bool reasonsOk = false;
        for (const EpochReport &r : run.observer->reports)
        {
            if (r.epoch + 1u == 3u)
            {
                reasonsOk = r.snapshots.size() == 1u && r.snapshots[0].isBest && !r.snapshots[0].isFixed;
            }
        }
        check(reasonsOk, "usecase FixedAndBest: best だけのエポックは is_best だけ");
    }
    {
        SnapshotConfig none;
        none.policy = SnapshotPolicy::None;
        check(runUsecase({0.1, 0.2}, 2u, none).store->saved.empty(), "usecase None: 何も保存しない");

        TrainingResumeState resume;
        resume.startEpoch = 2;
        resume.initialBest = 0.9;
        resume.hasInitialBest = true;
        const UsecaseRun resumed = runUsecase({0.1, 0.2, 0.3}, 5u, SnapshotConfig{}, resume);
        check(savedEpochs(*resumed.store) == std::vector<unsigned int>{4, 5}, "usecase 再開: 初期の重みは保存せず、残りの固定のエポックだけ");

        const UsecaseRun full = runUsecase({0.1, 0.2}, 2u, SnapshotConfig{}, {}, /*full=*/true);
        check(full.observer->reports.size() == 2u && full.observer->reports[0].snapshots.empty(),
              "usecase: 保存できなかったスナップショットは報告に載せず、学習は続く");
    }

    std::filesystem::remove_all(dir);

    if (failureCount == 0)
    {
        std::cout << "All snapshot tests passed." << std::endl;
        return 0;
    }
    std::cout << failureCount << " test(s) failed." << std::endl;
    return 1;
}
