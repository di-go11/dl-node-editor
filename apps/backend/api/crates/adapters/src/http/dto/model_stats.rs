// 層ごとの学習の状態とスナップショットの一覧の応答。
// docs/issues/2026-12-16/層ごとの勾配ノルムと重みのノルムの記録.md の (A)〜(D)
use entities::model::{EpochValues, WeightSnapshotList};
use entities::training::{
    ChannelReduction, ChannelVector, LayerEpochStats, ParameterEpochStats, WeightSnapshot,
};
use serde::{Deserialize, Serialize};

use super::training_config::SnapshotPrecisionDto;

// GET /models/{model_id}/layer-stats
#[derive(Debug, Serialize, PartialEq)]
pub struct LayerStatsDto {
    pub epochs: Vec<LayerStatsEpochDto>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct LayerStatsEpochDto {
    pub epoch: u32,
    // 層の並び順(グラフの実行順)
    pub layers: Vec<LayerEpochStatsDto>,
}

// 値がないもの(勾配がない・初期の重みが分からない・NaN / Inf)は null
#[derive(Debug, Serialize, PartialEq)]
pub struct LayerEpochStatsDto {
    pub node_id: String,
    pub grad_norm_mean: Option<f64>,
    pub grad_norm_max: Option<f64>,
    pub weight_norm: Option<f64>,
    pub update_ratio: Option<f64>,
    pub nonfinite_batches: u32,
    pub distance_from_init: Option<f64>,
    pub cosine_to_init: Option<f64>,
    pub distance_from_previous: Option<f64>,
}

impl From<Vec<EpochValues<LayerEpochStats>>> for LayerStatsDto {
    fn from(value: Vec<EpochValues<LayerEpochStats>>) -> Self {
        Self {
            epochs: value
                .into_iter()
                .map(|e| LayerStatsEpochDto {
                    epoch: e.epoch,
                    layers: e.values.into_iter().map(Into::into).collect(),
                })
                .collect(),
        }
    }
}

impl From<LayerEpochStats> for LayerEpochStatsDto {
    fn from(v: LayerEpochStats) -> Self {
        Self {
            node_id: v.node_id,
            grad_norm_mean: v.grad_norm_mean,
            grad_norm_max: v.grad_norm_max,
            weight_norm: v.weight_norm,
            update_ratio: v.update_ratio,
            nonfinite_batches: v.nonfinite_batches,
            distance_from_init: v.distance_from_init,
            cosine_to_init: v.cosine_to_init,
            distance_from_previous: v.distance_from_previous,
        }
    }
}

// GET /models/{model_id}/parameter-stats
#[derive(Debug, Serialize, PartialEq)]
pub struct ParameterStatsDto {
    pub epochs: Vec<ParameterStatsEpochDto>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct ParameterStatsEpochDto {
    pub epoch: u32,
    pub parameters: Vec<ParameterEpochStatsDto>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct ParameterEpochStatsDto {
    pub node_id: String,
    pub name: String,
    pub is_buffer: bool,
    pub shape: Vec<i64>,
    pub numel: u64,
    pub l2_norm: Option<f64>,
    pub mean: Option<f64>,
    pub std: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    pub near_zero_ratio: Option<f64>,
    // [min, max] を等分した区間ごとの個数。min / max がなければ空
    pub histogram: Vec<u64>,
}

impl From<Vec<EpochValues<ParameterEpochStats>>> for ParameterStatsDto {
    fn from(value: Vec<EpochValues<ParameterEpochStats>>) -> Self {
        Self {
            epochs: value
                .into_iter()
                .map(|e| ParameterStatsEpochDto {
                    epoch: e.epoch,
                    parameters: e.values.into_iter().map(Into::into).collect(),
                })
                .collect(),
        }
    }
}

impl From<ParameterEpochStats> for ParameterEpochStatsDto {
    fn from(v: ParameterEpochStats) -> Self {
        Self {
            node_id: v.node_id,
            name: v.name,
            is_buffer: v.is_buffer,
            shape: v.shape,
            numel: v.numel,
            l2_norm: v.l2_norm,
            mean: v.mean,
            std: v.std,
            min: v.min,
            max: v.max,
            near_zero_ratio: v.near_zero_ratio,
            histogram: v.histogram,
        }
    }
}

// GET /models/{model_id}/channel-vectors
#[derive(Debug, Serialize, PartialEq)]
pub struct ChannelVectorsDto {
    pub epochs: Vec<ChannelVectorsEpochDto>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct ChannelVectorsEpochDto {
    pub epoch: u32,
    pub channels: Vec<ChannelVectorDto>,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct ChannelVectorDto {
    pub node_id: String,
    pub name: String,
    pub is_buffer: bool,
    pub reduction: ChannelReductionDto,
    // NaN / Inf の要素は null
    pub values: Vec<Option<f32>>,
}

#[derive(Debug, Serialize, PartialEq, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum ChannelReductionDto {
    // 1 次元の値そのもの(bias、BN の γ・β・running_mean・running_var)
    Values,
    // 出力チャネルごとの L2 ノルム(Conv / Linear の weight)
    OutNorm,
}

impl From<Vec<EpochValues<ChannelVector>>> for ChannelVectorsDto {
    fn from(value: Vec<EpochValues<ChannelVector>>) -> Self {
        Self {
            epochs: value
                .into_iter()
                .map(|e| ChannelVectorsEpochDto {
                    epoch: e.epoch,
                    channels: e.values.into_iter().map(Into::into).collect(),
                })
                .collect(),
        }
    }
}

impl From<ChannelVector> for ChannelVectorDto {
    fn from(v: ChannelVector) -> Self {
        Self {
            node_id: v.node_id,
            name: v.name,
            is_buffer: v.is_buffer,
            reduction: match v.reduction {
                ChannelReduction::Values => ChannelReductionDto::Values,
                ChannelReduction::OutNorm => ChannelReductionDto::OutNorm,
            },
            values: v
                .values
                .into_iter()
                .map(|x| x.is_finite().then_some(x))
                .collect(),
        }
    }
}

// parameter-stats(省略可)と channel-vectors(必須)の node_id
#[derive(Debug, Deserialize)]
pub struct NodeQueryDto {
    pub node_id: Option<String>,
}

// GET /models/{model_id}/snapshots
#[derive(Debug, Serialize, PartialEq)]
pub struct WeightSnapshotsDto {
    pub snapshots: Vec<WeightSnapshotDto>,
    pub total_bytes: u64,
}

#[derive(Debug, Serialize, PartialEq)]
pub struct WeightSnapshotDto {
    // 終了したエポック数。学習開始前の初期の重みは 0
    pub epoch: u32,
    pub is_init: bool,
    pub is_fixed: bool,
    pub is_best: bool,
    pub precision: SnapshotPrecisionDto,
    pub bytes: u64,
}

impl From<WeightSnapshotList> for WeightSnapshotsDto {
    fn from(value: WeightSnapshotList) -> Self {
        Self {
            snapshots: value.snapshots.into_iter().map(Into::into).collect(),
            total_bytes: value.total_bytes,
        }
    }
}

impl From<WeightSnapshot> for WeightSnapshotDto {
    fn from(v: WeightSnapshot) -> Self {
        Self {
            epoch: v.epoch,
            is_init: v.is_init,
            is_fixed: v.is_fixed,
            is_best: v.is_best,
            precision: v.precision.into(),
            bytes: v.bytes,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use entities::training::config::SnapshotPrecision;
    use serde_json::json;

    #[test]
    fn layer_stats_convert_to_json_with_nulls() {
        let dto = LayerStatsDto::from(vec![EpochValues {
            epoch: 1,
            values: vec![LayerEpochStats {
                node_id: "conv".to_string(),
                grad_norm_mean: None,
                grad_norm_max: None,
                weight_norm: Some(2.0),
                update_ratio: Some(1e-3),
                nonfinite_batches: 0,
                distance_from_init: None,
                cosine_to_init: None,
                distance_from_previous: Some(0.5),
            }],
        }]);
        assert_eq!(
            serde_json::to_value(&dto).unwrap(),
            json!({"epochs": [{"epoch": 1, "layers": [{
                "node_id": "conv", "grad_norm_mean": null, "grad_norm_max": null,
                "weight_norm": 2.0, "update_ratio": 0.001, "nonfinite_batches": 0,
                "distance_from_init": null, "cosine_to_init": null, "distance_from_previous": 0.5
            }]}]})
        );
    }

    #[test]
    fn channel_vector_nonfinite_values_become_null() {
        let dto = ChannelVectorsDto::from(vec![EpochValues {
            epoch: 2,
            values: vec![ChannelVector {
                node_id: "bn".to_string(),
                name: "weight".to_string(),
                is_buffer: false,
                reduction: ChannelReduction::Values,
                values: vec![1.5, f32::NAN, f32::INFINITY],
            }],
        }]);
        assert_eq!(
            serde_json::to_value(&dto).unwrap(),
            json!({"epochs": [{"epoch": 2, "channels": [{
                "node_id": "bn", "name": "weight", "is_buffer": false,
                "reduction": "values", "values": [1.5, null, null]
            }]}]})
        );
    }

    #[test]
    fn snapshots_convert_to_json() {
        let dto = WeightSnapshotsDto::from(WeightSnapshotList {
            snapshots: vec![WeightSnapshot {
                epoch: 0,
                is_init: true,
                is_fixed: true,
                is_best: false,
                precision: SnapshotPrecision::Fp16,
                bytes: 10,
            }],
            total_bytes: 10,
        });
        assert_eq!(
            serde_json::to_value(&dto).unwrap(),
            json!({"snapshots": [{"epoch": 0, "is_init": true, "is_fixed": true, "is_best": false,
                                  "precision": "fp16", "bytes": 10}],
                   "total_bytes": 10})
        );
    }
}
