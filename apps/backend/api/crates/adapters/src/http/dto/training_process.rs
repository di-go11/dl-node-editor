use entities::training::{ClassificationMetrics, Metrics, SegmentationMetrics, TrainingProcess};
use serde::Serialize;

use super::model_stats::{LayerEpochStatsDto, WeightSnapshotDto};
use super::training_stop::TrainingJobStatusDto;

// TrainingProcess
#[derive(Debug, Serialize)]
pub struct TrainingProcessDto {
    pub epoch: u32,
    pub train_loss: f64,
    pub val_loss: f64,
    #[serde(flatten)]
    pub status: TrainingJobStatusDto,
    pub metrics: Option<MetricsDto>,
    pub epoch_elapsed_ms: u64,
    pub total_elapsed_ms: u64,
    // このエポックの最後のバッチで使った学習率。まだ 1 エポックも終わっていない・記録がないときは null
    pub learning_rate: Option<f64>,
    // 層ごとの学習の状態のうち、ノードごとの値とモデル全体の勾配ノルム(進捗画面で学習中から見る)。
    // パラメータごとの要約とチャネルのベクトルは重いので載せない(学習の記録の API で読む)。
    // まだ 1 エポックも終わっていない・送らない古い学習エンジンでは null
    pub model_stats: Option<ProgressModelStatsDto>,
    // このエポックの後に保存した重みのスナップショット(最初のエポックには初期の重みも入る)
    pub snapshots: Vec<WeightSnapshotDto>,
}

#[derive(Debug, Serialize)]
pub struct ProgressModelStatsDto {
    pub layers: Vec<LayerEpochStatsDto>,
    pub grad_norm_mean: Option<f64>,
    pub grad_norm_max: Option<f64>,
}

impl From<TrainingProcess> for TrainingProcessDto {
    fn from(value: TrainingProcess) -> Self {
        TrainingProcessDto {
            epoch: value.epoch,
            train_loss: value.train_loss,
            val_loss: value.val_loss,
            status: value.status.into(),
            metrics: value.metrics.map(Into::into),
            epoch_elapsed_ms: value.epoch_elapsed_time.as_millis() as u64,
            total_elapsed_ms: value.total_elapsed_time.as_millis() as u64,
            learning_rate: value.learning_rate,
            model_stats: value.model_stats.map(|stats| ProgressModelStatsDto {
                layers: stats.layers.into_iter().map(Into::into).collect(),
                grad_norm_mean: stats.grad_norm_mean,
                grad_norm_max: stats.grad_norm_max,
            }),
            snapshots: value.snapshots.into_iter().map(Into::into).collect(),
        }
    }
}

// Metrics
#[derive(Debug, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MetricsDto {
    Segmentation(SegmentationMetricsDto),
    Classification(ClassificationMetricsDto),
}

impl From<Metrics> for MetricsDto {
    fn from(value: Metrics) -> Self {
        match value {
            Metrics::Segmentation(metrics) => MetricsDto::Segmentation(metrics.into()),
            Metrics::Classification(metrics) => MetricsDto::Classification(metrics.into()),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct SegmentationMetricsDto {
    pub pixel_accuracy: f64,
    pub miou: f64,
    pub fw_iou: f64,
    pub mean_class_accuracy: f64,
    pub per_class_iou: Vec<f64>,
    pub confusion_matrix: Option<Vec<Vec<u64>>>,
}

impl From<SegmentationMetrics> for SegmentationMetricsDto {
    fn from(value: SegmentationMetrics) -> Self {
        SegmentationMetricsDto {
            pixel_accuracy: value.pixel_accuracy,
            miou: value.miou,
            fw_iou: value.fw_iou,
            mean_class_accuracy: value.mean_class_accuracy,
            per_class_iou: value.per_class_iou,
            confusion_matrix: value.confusion_matrix,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct ClassificationMetricsDto {
    pub accuracy: f64,
    pub macro_f1: f64,
    pub per_class_accuracy: Vec<f64>,
}

impl From<ClassificationMetrics> for ClassificationMetricsDto {
    fn from(value: ClassificationMetrics) -> Self {
        ClassificationMetricsDto {
            accuracy: value.accuracy,
            macro_f1: value.macro_f1,
            per_class_accuracy: value.per_class_accuracy,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use entities::training::TrainingJobStatus;
    use serde_json::json;
    use std::time::Duration;

    // TrainingProcess が GUI に返す想定の JSON まで変換できること
    #[test]
    fn training_process_converts_to_json() {
        let process = TrainingProcess {
            model_stats: None,
            snapshots: Vec::new(),
            epoch: 3,
            train_loss: 0.5,
            val_loss: 0.25,
            status: TrainingJobStatus::Running,
            metrics: Some(Metrics::Classification(ClassificationMetrics {
                accuracy: 0.75,
                macro_f1: 0.5,
                per_class_accuracy: vec![0.5, 1.0],
            })),
            epoch_elapsed_time: Duration::from_millis(1500),
            total_elapsed_time: Duration::from_secs(10),
            learning_rate: Some(0.001),
        };

        let actual = serde_json::to_value(TrainingProcessDto::from(process)).unwrap();

        assert_eq!(
            actual,
            json!({
                "epoch": 3,
                "train_loss": 0.5,
                "val_loss": 0.25,
                "status": "running",
                "metrics": {
                    "type": "classification",
                    "accuracy": 0.75,
                    "macro_f1": 0.5,
                    "per_class_accuracy": [0.5, 1.0]
                },
                "epoch_elapsed_ms": 1500,
                "total_elapsed_ms": 10000,
                "learning_rate": 0.001,
                "model_stats": null,
                "snapshots": []
            })
        );
    }

    // 失敗理由と metrics なしの状態も JSON に反映されること
    #[test]
    fn failed_process_without_metrics_converts_to_json() {
        let process = TrainingProcess {
            model_stats: None,
            snapshots: Vec::new(),
            epoch: 1,
            train_loss: 1.0,
            val_loss: 2.0,
            status: TrainingJobStatus::Failed {
                reason: "out of memory".to_string(),
            },
            metrics: None,
            epoch_elapsed_time: Duration::ZERO,
            total_elapsed_time: Duration::ZERO,
            learning_rate: None,
        };

        let actual = serde_json::to_value(TrainingProcessDto::from(process)).unwrap();

        assert_eq!(actual["status"], "failed");
        assert_eq!(actual["reason"], "out of memory");
        assert!(actual["metrics"].is_null());
    }

    // 層ごとの値と、保存したスナップショットも進捗に載る(パラメータとチャネルは載せない)
    #[test]
    fn layer_stats_and_snapshots_are_in_progress_json() {
        use entities::training::config::SnapshotPrecision;
        use entities::training::{LayerEpochStats, ModelStats, WeightSnapshot};
        let process = TrainingProcess {
            model_stats: Some(ModelStats {
                layers: vec![LayerEpochStats {
                    node_id: "conv".to_string(),
                    grad_norm_mean: Some(0.5),
                    grad_norm_max: None,
                    weight_norm: Some(2.0),
                    update_ratio: None,
                    nonfinite_batches: 1,
                    distance_from_init: None,
                    cosine_to_init: None,
                    distance_from_previous: None,
                }],
                parameters: Vec::new(),
                channels: Vec::new(),
                grad_norm_mean: Some(0.7),
                grad_norm_max: Some(1.5),
            }),
            snapshots: vec![WeightSnapshot {
                epoch: 0,
                is_init: true,
                is_fixed: true,
                is_best: false,
                precision: SnapshotPrecision::Fp32,
                bytes: 10,
            }],
            epoch: 1,
            train_loss: 1.0,
            val_loss: 1.0,
            status: TrainingJobStatus::Running,
            metrics: None,
            epoch_elapsed_time: Duration::ZERO,
            total_elapsed_time: Duration::ZERO,
            learning_rate: None,
        };

        let actual = serde_json::to_value(TrainingProcessDto::from(process)).unwrap();

        assert_eq!(
            actual["model_stats"],
            json!({
                "layers": [{
                    "node_id": "conv", "grad_norm_mean": 0.5, "grad_norm_max": null,
                    "weight_norm": 2.0, "update_ratio": null, "nonfinite_batches": 1,
                    "distance_from_init": null, "cosine_to_init": null, "distance_from_previous": null
                }],
                "grad_norm_mean": 0.7,
                "grad_norm_max": 1.5
            })
        );
        assert_eq!(
            actual["snapshots"],
            json!([{ "epoch": 0, "is_init": true, "is_fixed": true, "is_best": false,
                     "precision": "fp32", "bytes": 10 }])
        );
    }

    #[test]
    fn segmentation_metrics_are_tagged_with_type() {
        let metrics = Metrics::Segmentation(SegmentationMetrics {
            pixel_accuracy: 0.5,
            miou: 0.25,
            fw_iou: 0.75,
            mean_class_accuracy: 0.5,
            per_class_iou: vec![0.25],
            confusion_matrix: Some(vec![vec![3, 1], vec![0, 4]]),
        });

        let actual = serde_json::to_value(MetricsDto::from(metrics)).unwrap();

        assert_eq!(
            actual,
            json!({
                "type": "segmentation",
                "pixel_accuracy": 0.5,
                "miou": 0.25,
                "fw_iou": 0.75,
                "mean_class_accuracy": 0.5,
                "per_class_iou": [0.25],
                // 行 = 正解クラス, 列 = 予測クラス の 2 次元配列
                "confusion_matrix": [[3, 1], [0, 4]]
            })
        );
    }
}
