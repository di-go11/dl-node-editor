#pragma once

#include "analysis.grpc.pb.h"

#include "training/application/impl/StartTrainingCommand.hpp"
#include "training/entities/domain_objects/analysis/WeightAnalysis.hpp"

#include <atomic>
#include <functional>

// 最適化軌跡と損失ランドスケープ(analysis.proto)。計算そのものは関数で受け取る
// (ai_engine_grpc は torch をリンクしないため。合成は GrpcApp で行う)。
class WeightAnalysisServiceImpl final : public analysis::v1::WeightAnalysisService::Service
{
public:
    using TrajectoryFn = std::function<WeightTrajectory(const WeightAnalysisTarget &)>;
    using LandscapeFn = std::function<LossLandscape(const StartTrainingCommand &, const WeightAnalysisTarget &,
                                                    const LossLandscapeOptions &)>;
    using TrainingRunningFn = std::function<bool()>;

    // busy: 解析の実行中に立てる印。学習の開始側(GrpcApp の preflight)も見て、解析中の学習の開始を断る。
    // 印を立ててから学習中かを確かめるので、学習の開始と入れ違っても、どちらか一方だけが進む。
    WeightAnalysisServiceImpl(TrajectoryFn trajectory, LandscapeFn landscape, TrainingRunningFn trainingRunning,
                              std::atomic<bool> &busy);

    grpc::Status ComputeTrajectory(grpc::ServerContext *context, const analysis::v1::TrajectoryRequest *request,
                                   analysis::v1::TrajectoryResponse *response) override;
    grpc::Status ComputeLossLandscape(grpc::ServerContext *context, const analysis::v1::LossLandscapeRequest *request,
                                      analysis::v1::LossLandscapeResponse *response) override;

private:
    // 学習中・ほかの解析中でなければ fn を実行する。例外を gRPC の状態に変換する
    grpc::Status runExclusive(const std::function<void()> &fn);

    TrajectoryFn _trajectory;
    LandscapeFn _landscape;
    TrainingRunningFn _trainingRunning;
    std::atomic<bool> &_busy;
};
