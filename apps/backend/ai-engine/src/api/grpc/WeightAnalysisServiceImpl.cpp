#include "api/grpc/WeightAnalysisServiceImpl.hpp"

#include "api/grpc/TrainingProtoMapper.hpp"
#include "checkpoint/entities/ModelId.hpp"
#include "training/application/interfaces/ITrainingJobManager.hpp"

#include <stdexcept>
#include <utility>

namespace
{
    WeightAnalysisTarget toTarget(const analysis::v1::AnalysisTarget &proto)
    {
        if (!isValidModelId(proto.model_id()))
        {
            throw std::invalid_argument("model_id is empty or contains characters other than alphanumerics, '-' and '_': " +
                                        proto.model_id());
        }
        WeightAnalysisTarget target;
        target.modelId = proto.model_id();
        target.nodeId = proto.node_id();
        if (proto.has_center_epoch())
        {
            target.centerEpoch = proto.center_epoch().value();
        }
        return target;
    }

    void toProto(const TrajectoryPoint &point, analysis::v1::TrajectoryPoint *out)
    {
        out->set_epoch(point.epoch);
        out->set_x(point.x);
        out->set_y(point.y);
        out->set_z(point.z);
    }

    template <typename Field>
    void assign(const std::vector<double> &values, Field *field)
    {
        field->Reserve(static_cast<int>(values.size()));
        for (const double v : values)
        {
            field->Add(v);
        }
    }

    // 「学習中・ほかの解析中」の印を、例外でも必ず下ろす
    class BusyGuard
    {
    public:
        explicit BusyGuard(std::atomic<bool> &busy) : _busy(busy) {}
        ~BusyGuard() { _busy.store(false); }
        BusyGuard(const BusyGuard &) = delete;
        BusyGuard &operator=(const BusyGuard &) = delete;

    private:
        std::atomic<bool> &_busy;
    };
}

WeightAnalysisServiceImpl::WeightAnalysisServiceImpl(TrajectoryFn trajectory, LandscapeFn landscape,
                                                     TrainingRunningFn trainingRunning, std::atomic<bool> &busy)
    : _trajectory(std::move(trajectory)), _landscape(std::move(landscape)), _trainingRunning(std::move(trainingRunning)),
      _busy(busy)
{
}

grpc::Status WeightAnalysisServiceImpl::runExclusive(const std::function<void()> &fn)
{
    bool expected = false;
    if (!_busy.compare_exchange_strong(expected, true))
    {
        return grpc::Status(grpc::StatusCode::ABORTED, "別の解析を実行中です");
    }
    BusyGuard guard(_busy);
    if (_trainingRunning())
    {
        return grpc::Status(grpc::StatusCode::ABORTED, "学習の実行中は解析できません。学習が終わってから実行してください");
    }
    try
    {
        fn();
        return grpc::Status::OK;
    }
    catch (const WeightAnalysisPreconditionError &e)
    {
        return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, e.what());
    }
    catch (const DatasetUnreadableError &e)
    {
        return grpc::Status(grpc::StatusCode::FAILED_PRECONDITION, e.what());
    }
    catch (const std::invalid_argument &e)
    {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, e.what());
    }
    catch (const std::exception &e)
    {
        return grpc::Status(grpc::StatusCode::INTERNAL, e.what());
    }
}

grpc::Status WeightAnalysisServiceImpl::ComputeTrajectory(grpc::ServerContext * /*context*/,
                                                          const analysis::v1::TrajectoryRequest *request,
                                                          analysis::v1::TrajectoryResponse *response)
{
    return runExclusive([&] {
        const WeightTrajectory result = _trajectory(toTarget(request->target()));
        response->set_center_epoch(result.centerEpoch);
        response->set_parameter_count(result.parameterCount);
        for (const TrajectoryPoint &p : result.points)
        {
            toProto(p, response->add_points());
        }
        assign(result.explainedVarianceRatio, response->mutable_explained_variance_ratio());
    });
}

grpc::Status WeightAnalysisServiceImpl::ComputeLossLandscape(grpc::ServerContext * /*context*/,
                                                             const analysis::v1::LossLandscapeRequest *request,
                                                             analysis::v1::LossLandscapeResponse *response)
{
    return runExclusive([&] {
        const WeightAnalysisTarget target = toTarget(request->target());
        if (!request->has_config())
        {
            throw std::invalid_argument("config(学習の設定)がありません");
        }
        const StartTrainingCommand command = toStartTrainingCommand(request->config());
        LossLandscapeOptions options;
        options.gridSize = request->grid_size();
        options.batchCount = request->batch_count();
        options.rangeScale = request->range_scale();

        const LossLandscape result = _landscape(command, target, options);
        response->set_center_epoch(result.centerEpoch);
        response->set_parameter_count(result.parameterCount);
        response->set_direction_kind(result.directionKind == LandscapeDirectionKind::Pca
                                         ? analysis::v1::LANDSCAPE_DIRECTION_KIND_PCA
                                         : analysis::v1::LANDSCAPE_DIRECTION_KIND_RANDOM);
        assign(result.xs, response->mutable_xs());
        assign(result.ys, response->mutable_ys());
        assign(result.losses, response->mutable_losses());
        assign(result.gradX, response->mutable_grad_x());
        assign(result.gradY, response->mutable_grad_y());
        for (const TrajectoryPoint &p : result.trajectory)
        {
            toProto(p, response->add_trajectory());
        }
        assign(result.explainedVarianceRatio, response->mutable_explained_variance_ratio());
    });
}
