#pragma once

#include "training/entities/domain_objects/metrics/EpochMetrics.hpp"
#include "training/entities/domain_objects/snapshot/SnapshotRecord.hpp"
#include "training/entities/domain_objects/stats/ModelStatsReport.hpp"

#include <cstdint>
#include <optional>
#include <vector>

// 1エポック分の学習結果。TrainModelUsecase が ITrainingProgressObserver::onEpochCompleted で渡す。
struct EpochReport
{
    unsigned int epoch = 0;      // 完了したエポック番号
    double trainLoss = 0.0;      // 学習側は loss だけ(タスク別の指標は計算していない)
    EpochMetrics validation;     // 検証側の loss と TaskMetrics
    uint64_t epochElapsedMs = 0; // このエポックにかかった時間
    uint64_t totalElapsedMs = 0; // 学習開始からの累計時間
    double learningRate = 0.0;   // このエポックの最後のバッチで使った学習率(Optimizer から読んだ値)
    // 層ごとの学習の状態。集計しない学習器(テスト用など)では nullopt
    std::optional<ModelStatsReport> modelStats;
    // このエポックの後に保存したスナップショット。最初のエポックの報告には、学習開始前の初期の重み(epoch 0)も入る
    std::vector<SnapshotRecord> snapshots;
};
