#pragma once

#include "training/application/impl/StartTrainingCommand.hpp"
#include "training/entities/domain_objects/analysis/WeightAnalysis.hpp"
#include "training/infrastructure/serve/TrainingRuntimeConfig.hpp"

#include <string>
#include <vector>

// 最適化軌跡と損失ランドスケープの合成層(docs/issues/2026-12-22/最適化軌跡と損失ランドスケープ.md)。
// どちらも <checkpointDir>/snapshots/<modelId>/eNNNNN.pt(学習中に保存したスナップショット)から計算する。
// 始められないとき(スナップショットがない・中心のエポックがない・ノードにパラメータがない)は
// WeightAnalysisPreconditionError を投げる。

// スナップショットのあるエポック(小さい順)
std::vector<unsigned int> listSnapshotEpochs(const std::string &checkpointDir, const std::string &modelId);

// (B) 最適化軌跡。CPU で計算する(学習の GPU を使わない)
WeightTrajectory computeWeightTrajectory(const std::string &checkpointDir, const WeightAnalysisTarget &target);

// (A) 損失ランドスケープ。command は学習の設定(データセット・loss・device・batch など。modelGraph は使わない)。
// モデルはスナップショットに入っている構造から作り、fp32 で計算する。
LossLandscape computeLossLandscape(const TrainingRuntimeConfig &runtime, const std::string &checkpointDir,
                                   const StartTrainingCommand &command, const WeightAnalysisTarget &target,
                                   const LossLandscapeOptions &options);
