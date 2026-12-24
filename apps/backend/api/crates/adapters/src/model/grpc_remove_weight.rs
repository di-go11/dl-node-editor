use crate::pb::checkpoint::v1::{self as checkpoint_pb};
use checkpoint_pb::checkpoint_service_client::CheckpointServiceClient;
use tonic::transport::Channel;
use usecases::model::ports::{SnapshotFileRemover, WeightFileRemover};

use entities::model::ModelId;
use usecases::model::error::RemoveModelError;

pub struct GrpcWeightFileRemover {
    client: CheckpointServiceClient<Channel>,
}

impl GrpcWeightFileRemover {
    pub fn new(channel: Channel) -> Self {
        Self {
            client: CheckpointServiceClient::new(channel),
        }
    }
}

impl WeightFileRemover for GrpcWeightFileRemover {
    async fn remove_weight_files(&self, model_id: &ModelId) -> Result<(), RemoveModelError> {
        let request = checkpoint_pb::RemoveCheckpointRequest::from(model_id);
        let response = self
            .client
            .clone()
            .remove_checkpoint(request)
            .await
            .map_err(|status| RemoveModelError::EngineUnavailable(status.to_string()))?
            .into_inner();
        if !response.success {
            return Err(RemoveModelError::WeightRemoveFailed(response.message));
        }
        Ok(())
    }
}

// スナップショットの置き場(ディレクトリ)の削除も、重みファイルと同じく C++ に頼む(置き場の規則は C++ だけが持つ)
impl SnapshotFileRemover for GrpcWeightFileRemover {
    async fn remove_snapshot_files(&self, model_id: &ModelId) -> Result<(), RemoveModelError> {
        let request = checkpoint_pb::RemoveSnapshotsRequest::from(model_id);
        let response = self
            .client
            .clone()
            .remove_snapshots(request)
            .await
            .map_err(|status| RemoveModelError::EngineUnavailable(status.to_string()))?
            .into_inner();
        if !response.success {
            return Err(RemoveModelError::WeightRemoveFailed(response.message));
        }
        Ok(())
    }
}
