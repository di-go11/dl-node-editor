use entities::model::ModelId;

use crate::pb::checkpoint::v1::{self as checkpoint_pb};

impl From<&ModelId> for checkpoint_pb::RemoveCheckpointRequest {
    fn from(value: &ModelId) -> Self {
        checkpoint_pb::RemoveCheckpointRequest {
            model_id: value.as_str().to_string(),
        }
    }
}

impl From<&ModelId> for checkpoint_pb::RemoveSnapshotsRequest {
    fn from(value: &ModelId) -> Self {
        checkpoint_pb::RemoveSnapshotsRequest {
            model_id: value.as_str().to_string(),
        }
    }
}
