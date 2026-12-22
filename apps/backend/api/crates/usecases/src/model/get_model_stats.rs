use super::{error::ModelRepositoryError, ports::ModelStatsProvider};
use entities::{
    model::{EpochValues, ModelId, WeightSnapshotList},
    training::{ChannelVector, LayerEpochStats, ParameterEpochStats},
};

// 層ごとの学習の状態とスナップショットの一覧を取得する(学習の記録の画面の「層ごとの状態」「パラメータ」「スナップショット」)
#[derive(Debug, Clone)]
pub struct GetModelStats<P> {
    provider: P,
}

impl<P> GetModelStats<P>
where
    P: ModelStatsProvider,
{
    pub fn new(provider: P) -> Self {
        Self { provider }
    }

    pub async fn layer_stats(
        &self,
        model_id: &ModelId,
    ) -> Result<Vec<EpochValues<LayerEpochStats>>, ModelRepositoryError> {
        Ok(self.provider.fetch_layer_stats(model_id).await?)
    }

    pub async fn parameter_stats(
        &self,
        model_id: &ModelId,
        node_id: Option<&str>,
    ) -> Result<Vec<EpochValues<ParameterEpochStats>>, ModelRepositoryError> {
        Ok(self
            .provider
            .fetch_parameter_stats(model_id, node_id)
            .await?)
    }

    pub async fn channel_vectors(
        &self,
        model_id: &ModelId,
        node_id: &str,
    ) -> Result<Vec<EpochValues<ChannelVector>>, ModelRepositoryError> {
        Ok(self
            .provider
            .fetch_channel_vectors(model_id, node_id)
            .await?)
    }

    pub async fn snapshots(
        &self,
        model_id: &ModelId,
    ) -> Result<WeightSnapshotList, ModelRepositoryError> {
        Ok(self.provider.fetch_snapshots(model_id).await?)
    }
}
