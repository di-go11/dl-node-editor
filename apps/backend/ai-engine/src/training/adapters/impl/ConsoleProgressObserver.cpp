#include "ConsoleProgressObserver.hpp"

#include "training/entities/domain_objects/metrics/MonitoredMetric.hpp"

#include <cstdint>
#include <iostream>
#include <optional>
#include <string>

namespace
{
    const char *statusName(TrainingStatus status)
    {
        switch (status)
        {
        case TrainingStatus::Idle:
            return "Idle";
        case TrainingStatus::Running:
            return "Running";
        case TrainingStatus::Completed:
            return "Completed";
        case TrainingStatus::Failed:
            return "Failed";
        case TrainingStatus::Stopped:
            return "Stopped";
        }
        return "Unknown";
    }
}

void ConsoleProgressObserver::onEpochCompleted(const EpochReport &report)
{
    std::cout << "epoch " << report.epoch
              << " | train_loss=" << report.trainLoss
              << " | val_loss=" << report.validation.loss
              << " | val " << describe(report.validation.taskMetrics)
              << " | " << report.epochElapsedMs << "ms"
              << std::endl;
    // 層ごとの学習の状態の要約(値そのものは gRPC の進捗で送り、DB に記録する)
    if (report.modelStats.has_value())
    {
        const ModelStatsReport &stats = *report.modelStats;
        std::uint64_t nonfinite = 0;
        for (const LayerEpochStats &layer : stats.layers)
        {
            nonfinite += layer.nonfiniteBatches;
        }
        const auto value = [](const std::optional<double> &v) { return v.has_value() ? std::to_string(*v) : std::string("null"); };
        std::cout << "  -> layer stats: " << stats.layers.size() << " layers"
                  << " | grad_norm mean=" << value(stats.gradNormMean)
                  << " max=" << value(stats.gradNormMax)
                  << " | nonfinite batches=" << nonfinite
                  << std::endl;
    }
}

void ConsoleProgressObserver::onFinished(TrainingStatus status, const std::string &errorMessage)
{
    std::cout << "training finished: " << statusName(status);
    if (!errorMessage.empty())
    {
        std::cout << " (" << errorMessage << ")";
    }
    std::cout << std::endl;
}
