#pragma once

#include <memory>
#include <optional>
#include "training/application/interfaces/IModelTrainer.hpp"

class IModel;
class ILoss;
class IOptimizer;
class ILearningRateScheduler;
class IDatasetRepository;
class IModelStatsCollector;
struct EpochMetrics;

class TorchModelTrainer : public IModelTrainer
{
private:
    const std::shared_ptr<IModel> _model;
    const std::shared_ptr<ILoss> _loss;
    const std::shared_ptr<IOptimizer> _optimizer;
    const std::shared_ptr<ILearningRateScheduler> _lrScheduler; // nullptr なら学習率を変えない(Optimizer の設定値のまま)
    const std::shared_ptr<IModelStatsCollector> _statsCollector; // nullptr なら層ごとの統計を集計しない
    std::optional<ModelStatsReport> _lastStats;                   // 直前の trainOneEpoch の集計

public:
    TorchModelTrainer(
        const std::shared_ptr<IModel> &model,
        const std::shared_ptr<ILoss> &loss,
        const std::shared_ptr<IOptimizer> &optimizer,
        const std::shared_ptr<ILearningRateScheduler> &lrScheduler,
        const std::shared_ptr<IModelStatsCollector> &statsCollector = nullptr);
    ~TorchModelTrainer() override;

    EpochMetrics trainOneEpoch(IDatasetRepository &trainData, unsigned int nowEpoch) override;
    double learningRate() const override;
    std::optional<ModelStatsReport> modelStats() const override;
};
