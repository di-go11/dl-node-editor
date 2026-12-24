use crate::pb::analysis::v1::{self as analysis_pb};
use crate::pb::training::v1::StartTrainingRequest as StartTrainingRequestPb;
use analysis_pb::weight_analysis_service_client::WeightAnalysisServiceClient;
use entities::model::{
    AnalysisTarget, LandscapeDirectionKind, LandscapeOptions, LossLandscape, ModelId,
    TrajectoryPoint, WeightTrajectory,
};
use entities::training::config::TrainingConfig;
use std::time::Duration;
use tonic::{transport::Channel, Code, Status};
use usecases::model::{error::WeightAnalysisError, ports::WeightAnalyzer};

// 地形は格子の点ごとに forward と backward を回すので、数分かかることがある
const LANDSCAPE_TIMEOUT: Duration = Duration::from_secs(30 * 60);
const TRAJECTORY_TIMEOUT: Duration = Duration::from_secs(10 * 60);

// 重みの解析を学習エンジン(C++)の WeightAnalysisService に頼む
pub struct GrpcWeightAnalyzer {
    client: WeightAnalysisServiceClient<Channel>,
}

impl GrpcWeightAnalyzer {
    pub fn new(channel: Channel) -> Self {
        Self {
            // 地形の応答は最大 41×41 の格子 × 3 つの値(約 40 KB)なので、既定の上限(4 MB)で足りる
            client: WeightAnalysisServiceClient::new(channel),
        }
    }
}

fn target_to_proto(model_id: &ModelId, target: &AnalysisTarget) -> analysis_pb::AnalysisTarget {
    analysis_pb::AnalysisTarget {
        model_id: model_id.as_str().to_string(),
        node_id: target.node_id.clone().unwrap_or_default(),
        center_epoch: target.center_epoch,
    }
}

fn point_from_proto(point: analysis_pb::TrajectoryPoint) -> TrajectoryPoint {
    TrajectoryPoint {
        epoch: point.epoch,
        x: point.x,
        y: point.y,
        z: point.z,
    }
}

fn error_from_status(status: Status) -> WeightAnalysisError {
    let message = status.message().to_string();
    match status.code() {
        // 学習中・ほかの解析中
        Code::Aborted => WeightAnalysisError::Busy(message),
        Code::FailedPrecondition => WeightAnalysisError::Precondition(message),
        Code::InvalidArgument => WeightAnalysisError::InvalidRequest(message),
        Code::Unavailable | Code::DeadlineExceeded | Code::Cancelled => {
            WeightAnalysisError::EngineUnavailable(status.to_string())
        }
        _ => WeightAnalysisError::Failed(status.to_string()),
    }
}

fn trajectory_from_proto(response: analysis_pb::TrajectoryResponse) -> WeightTrajectory {
    WeightTrajectory {
        center_epoch: response.center_epoch,
        parameter_count: response.parameter_count,
        points: response.points.into_iter().map(point_from_proto).collect(),
        explained_variance_ratio: response.explained_variance_ratio,
    }
}

fn landscape_from_proto(
    response: analysis_pb::LossLandscapeResponse,
) -> Result<LossLandscape, WeightAnalysisError> {
    let direction_kind =
        match analysis_pb::LandscapeDirectionKind::try_from(response.direction_kind) {
            Ok(analysis_pb::LandscapeDirectionKind::Pca) => LandscapeDirectionKind::Pca,
            Ok(analysis_pb::LandscapeDirectionKind::Random) => LandscapeDirectionKind::Random,
            _ => {
                return Err(WeightAnalysisError::Failed(format!(
                    "unknown direction_kind: {}",
                    response.direction_kind
                )))
            }
        };
    let cells = response.xs.len() * response.ys.len();
    if response.losses.len() != cells
        || response.grad_x.len() != cells
        || response.grad_y.len() != cells
    {
        return Err(WeightAnalysisError::Failed(format!(
            "landscape grid size mismatch: {}x{} but {} losses",
            response.xs.len(),
            response.ys.len(),
            response.losses.len()
        )));
    }
    Ok(LossLandscape {
        center_epoch: response.center_epoch,
        parameter_count: response.parameter_count,
        direction_kind,
        xs: response.xs,
        ys: response.ys,
        losses: response.losses,
        grad_x: response.grad_x,
        grad_y: response.grad_y,
        trajectory: response
            .trajectory
            .into_iter()
            .map(point_from_proto)
            .collect(),
        explained_variance_ratio: response.explained_variance_ratio,
    })
}

impl WeightAnalyzer for GrpcWeightAnalyzer {
    async fn trajectory(
        &self,
        model_id: &ModelId,
        target: &AnalysisTarget,
    ) -> Result<WeightTrajectory, WeightAnalysisError> {
        let mut request = tonic::Request::new(analysis_pb::TrajectoryRequest {
            target: Some(target_to_proto(model_id, target)),
        });
        request.set_timeout(TRAJECTORY_TIMEOUT);
        let response = self
            .client
            .clone()
            .compute_trajectory(request)
            .await
            .map_err(error_from_status)?
            .into_inner();
        Ok(trajectory_from_proto(response))
    }

    async fn loss_landscape(
        &self,
        model_id: &ModelId,
        config: &TrainingConfig,
        target: &AnalysisTarget,
        options: &LandscapeOptions,
    ) -> Result<LossLandscape, WeightAnalysisError> {
        let mut training_config = StartTrainingRequestPb::from(config);
        training_config.model_id = model_id.as_str().to_string();
        let mut request = tonic::Request::new(analysis_pb::LossLandscapeRequest {
            target: Some(target_to_proto(model_id, target)),
            config: Some(training_config),
            grid_size: options.grid_size(),
            batch_count: options.batch_count(),
            range_scale: options.range_scale(),
        });
        request.set_timeout(LANDSCAPE_TIMEOUT);
        let response = self
            .client
            .clone()
            .compute_loss_landscape(request)
            .await
            .map_err(error_from_status)?
            .into_inner();
        landscape_from_proto(response)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_codes_map_to_errors() {
        assert!(matches!(
            error_from_status(Status::aborted("busy")),
            WeightAnalysisError::Busy(m) if m == "busy"
        ));
        assert!(matches!(
            error_from_status(Status::failed_precondition("no snapshots")),
            WeightAnalysisError::Precondition(m) if m == "no snapshots"
        ));
        assert!(matches!(
            error_from_status(Status::invalid_argument("bad")),
            WeightAnalysisError::InvalidRequest(_)
        ));
        assert!(matches!(
            error_from_status(Status::unavailable("down")),
            WeightAnalysisError::EngineUnavailable(_)
        ));
        assert!(matches!(
            error_from_status(Status::internal("oops")),
            WeightAnalysisError::Failed(_)
        ));
    }

    #[test]
    fn target_without_node_is_whole_model() {
        let proto = target_to_proto(&ModelId::new("m").unwrap(), &AnalysisTarget::default());
        assert_eq!(proto.node_id, "");
        assert_eq!(proto.center_epoch, None);
        let proto = target_to_proto(
            &ModelId::new("m").unwrap(),
            &AnalysisTarget {
                node_id: Some("conv1".to_string()),
                center_epoch: Some(4),
            },
        );
        assert_eq!(proto.node_id, "conv1");
        assert_eq!(proto.center_epoch, Some(4));
    }

    fn landscape_response(cells: usize) -> analysis_pb::LossLandscapeResponse {
        analysis_pb::LossLandscapeResponse {
            center_epoch: 2,
            parameter_count: 5,
            direction_kind: analysis_pb::LandscapeDirectionKind::Pca as i32,
            xs: vec![-1.0, 0.0, 1.0],
            ys: vec![-1.0, 0.0, 1.0],
            losses: vec![0.5; cells],
            grad_x: vec![0.0; cells],
            grad_y: vec![0.0; cells],
            trajectory: vec![analysis_pb::TrajectoryPoint {
                epoch: 2,
                x: 0.0,
                y: 0.0,
                z: 0.0,
            }],
            explained_variance_ratio: vec![0.9, 0.1],
        }
    }

    #[test]
    fn landscape_is_converted() {
        let landscape = landscape_from_proto(landscape_response(9)).unwrap();
        assert_eq!(landscape.direction_kind, LandscapeDirectionKind::Pca);
        assert_eq!(landscape.losses.len(), 9);
        assert_eq!(landscape.trajectory.len(), 1);
    }

    #[test]
    fn landscape_with_wrong_cell_count_is_rejected() {
        assert!(landscape_from_proto(landscape_response(8)).is_err());
    }

    #[test]
    fn unspecified_direction_is_rejected() {
        let mut response = landscape_response(9);
        response.direction_kind = 0;
        assert!(landscape_from_proto(response).is_err());
    }
}
