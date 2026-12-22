// StreamProcessResponseをTrainingProcessに変換するためのTryFrom実装
use crate::pb::training::v1 as pb;
use entities::training::config::SnapshotPrecision;
use entities::training::{
    finite, ChannelReduction, ChannelVector, ClassificationMetrics, LayerEpochStats, Metrics,
    ModelStats, ParameterEpochStats, SegmentationMetrics, TrainingJobStatus, TrainingProcess,
    WeightSnapshot,
};
use std::time::Duration;

use super::error::TrainingConversionError;

impl From<pb::stream_progress_response::Metrics> for Metrics {
    fn from(value: pb::stream_progress_response::Metrics) -> Self {
        use pb::stream_progress_response::Metrics as pbMetrics;
        match value {
            pbMetrics::Classification(m) => Metrics::Classification(m.into()),
            pbMetrics::Segmentation(m) => Metrics::Segmentation(m.into()),
        }
    }
}

impl From<pb::SegmentationMetrics> for SegmentationMetrics {
    fn from(value: pb::SegmentationMetrics) -> Self {
        let confusion_matrix_l: Option<Vec<Vec<u64>>>;
        let class_size = value.per_class_iou.len();
        let c_matrix_size = value.confusion_matrix.len();
        if class_size.pow(2) == c_matrix_size {
            let mut i = 0;
            let mut confusion_maxrix_value: Vec<Vec<u64>> = Vec::new();
            while class_size > i {
                confusion_maxrix_value
                    .push(value.confusion_matrix[i * class_size..(i + 1) * class_size].to_vec());
                i += 1;
            }
            confusion_matrix_l = Some(confusion_maxrix_value)
        } else {
            confusion_matrix_l = None
        }

        Self {
            pixel_accuracy: value.pixel_acc,
            miou: value.miou,
            fw_iou: value.fw_iou,
            mean_class_accuracy: value.mean_class_accuracy,
            per_class_iou: value.per_class_iou,
            confusion_matrix: confusion_matrix_l, // 新規追加機能だから念のためNoneを許可できるようにしておく
        }
    }
}

impl From<pb::ClassificationMetrics> for ClassificationMetrics {
    fn from(value: pb::ClassificationMetrics) -> Self {
        Self {
            accuracy: value.accuracy,
            macro_f1: value.macro_f1,
            per_class_accuracy: value.per_class_accuracy,
        }
    }
}

// DoubleValue(未設定なら None)のうち、有限の値だけを Some にする
fn finite_opt(value: Option<f64>) -> Option<f64> {
    value.and_then(finite)
}

impl From<pb::LayerEpochStats> for LayerEpochStats {
    fn from(value: pb::LayerEpochStats) -> Self {
        Self {
            node_id: value.node_id,
            grad_norm_mean: finite_opt(value.grad_norm_mean),
            grad_norm_max: finite_opt(value.grad_norm_max),
            weight_norm: finite(value.weight_norm),
            update_ratio: finite_opt(value.update_ratio),
            nonfinite_batches: value.nonfinite_batches,
            distance_from_init: finite_opt(value.distance_from_init),
            cosine_to_init: finite_opt(value.cosine_to_init),
            distance_from_previous: finite_opt(value.distance_from_previous),
        }
    }
}

impl From<pb::ParameterEpochStats> for ParameterEpochStats {
    fn from(value: pb::ParameterEpochStats) -> Self {
        Self {
            node_id: value.node_id,
            name: value.name,
            is_buffer: value.is_buffer,
            shape: value.shape,
            numel: value.numel,
            l2_norm: finite(value.l2_norm),
            mean: finite(value.mean),
            std: finite(value.std),
            min: finite(value.min),
            max: finite(value.max),
            near_zero_ratio: finite(value.near_zero_ratio),
            histogram: value.histogram,
        }
    }
}

impl From<pb::ChannelVector> for ChannelVector {
    fn from(value: pb::ChannelVector) -> Self {
        // 知らない値は Values として扱う(値そのものを表示するだけなので壊れない)
        let reduction = match pb::ChannelReduction::try_from(value.reduction) {
            Ok(pb::ChannelReduction::OutNorm) => ChannelReduction::OutNorm,
            _ => ChannelReduction::Values,
        };
        Self {
            node_id: value.node_id,
            name: value.name,
            is_buffer: value.is_buffer,
            reduction,
            values: value.values,
        }
    }
}

impl From<pb::ModelStats> for ModelStats {
    fn from(value: pb::ModelStats) -> Self {
        Self {
            layers: value.layers.into_iter().map(Into::into).collect(),
            parameters: value.parameters.into_iter().map(Into::into).collect(),
            channels: value.channels.into_iter().map(Into::into).collect(),
            grad_norm_mean: finite_opt(value.grad_norm_mean),
            grad_norm_max: finite_opt(value.grad_norm_max),
        }
    }
}

impl TryFrom<pb::WeightSnapshot> for WeightSnapshot {
    type Error = TrainingConversionError;
    fn try_from(value: pb::WeightSnapshot) -> Result<Self, Self::Error> {
        let precision = match pb::SnapshotPrecision::try_from(value.precision) {
            Ok(pb::SnapshotPrecision::Fp32) => SnapshotPrecision::Fp32,
            Ok(pb::SnapshotPrecision::Fp16) => SnapshotPrecision::Fp16,
            Err(_) => {
                return Err(TrainingConversionError::UnknownSnapshotPrecision(
                    value.precision,
                ))
            }
        };
        Ok(Self {
            epoch: value.epoch,
            is_init: value.is_init,
            is_fixed: value.is_fixed,
            is_best: value.is_best,
            precision,
            bytes: value.bytes,
        })
    }
}

// proto の TrainingStatus(i32) をドメインの TrainingJobStatus に変換する。
// StreamProgressResponse と StopTrainingResponse の両方で使う。
// error_message は Failed のときだけ reason として使う(Stop のように持たないレスポンスでは空文字を渡す)
pub(super) fn status_from_proto(
    status: i32,
    error_message: &str,
) -> Result<TrainingJobStatus, TrainingConversionError> {
    let pb_status = pb::TrainingStatus::try_from(status)
        .map_err(|_| TrainingConversionError::UnknownTrainingStatus(status))?;
    match pb_status {
        pb::TrainingStatus::Idle => Ok(TrainingJobStatus::Idle),
        pb::TrainingStatus::Running => Ok(TrainingJobStatus::Running),
        pb::TrainingStatus::Completed => Ok(TrainingJobStatus::Completed),
        pb::TrainingStatus::Failed => Ok(TrainingJobStatus::Failed {
            reason: error_message.to_string(),
        }),
        pb::TrainingStatus::Stopped => Ok(TrainingJobStatus::Stopped),
        pb::TrainingStatus::Unspecified => Err(TrainingConversionError::UnspecifiedJobStatusType),
    }
}

impl TryFrom<pb::StreamProgressResponse> for TrainingProcess {
    type Error = TrainingConversionError;
    fn try_from(value: pb::StreamProgressResponse) -> Result<Self, Self::Error> {
        let status = status_from_proto(value.status, &value.error_message)?;
        let snapshots = value
            .snapshots
            .into_iter()
            .map(WeightSnapshot::try_from)
            .collect::<Result<Vec<_>, _>>()?;
        Ok(TrainingProcess {
            // epoch = 0(終了の通知)には載らない
            model_stats: value.model_stats.map(ModelStats::from),
            snapshots,
            epoch: value.epoch,
            train_loss: value.train_loss,
            val_loss: value.val_loss,
            status,
            metrics: value.metrics.map(Metrics::from),
            epoch_elapsed_time: Duration::from_millis(value.epoch_elapsed_ms),
            total_elapsed_time: Duration::from_millis(value.total_elapsed_ms),
            // epoch = 0 は「まだ 1 エポックも終わっていない」で、学習率は送られない(0 が入る)
            learning_rate: (value.epoch > 0).then_some(value.learning_rate),
        })
    }
}

// 各テストモジュールで共通に使う、正常なレスポンス。
// テストごとに検証したいフィールドだけを構造体更新構文(..valid_response())で上書きする
#[cfg(test)]
fn valid_response() -> pb::StreamProgressResponse {
    pb::StreamProgressResponse {
        epoch: 1,
        train_loss: 0.5,
        val_loss: 0.4,
        status: pb::TrainingStatus::Running as i32,
        metrics: None,
        epoch_elapsed_ms: 1000,
        total_elapsed_ms: 2000,
        error_message: String::new(),
        learning_rate: 0.001,
        model_stats: None,
        snapshots: Vec::new(),
    }
}

#[cfg(test)]
mod status_tests {
    use super::*;

    fn test_try_from(status: i32, expected: Result<TrainingJobStatus, TrainingConversionError>) {
        let response = pb::StreamProgressResponse {
            status,
            ..valid_response()
        };
        let result = TrainingProcess::try_from(response).map(|process| process.status);
        assert_eq!(result, expected);
    }

    // 正常系
    #[test]
    fn idle_converts_to_domain_idle() {
        test_try_from(pb::TrainingStatus::Idle as i32, Ok(TrainingJobStatus::Idle));
    }

    #[test]
    fn running_converts_to_domain_running() {
        test_try_from(
            pb::TrainingStatus::Running as i32,
            Ok(TrainingJobStatus::Running),
        );
    }

    #[test]
    fn completed_converts_to_domain_completed() {
        test_try_from(
            pb::TrainingStatus::Completed as i32,
            Ok(TrainingJobStatus::Completed),
        );
    }

    #[test]
    fn stopped_converts_to_domain_stopped() {
        test_try_from(
            pb::TrainingStatus::Stopped as i32,
            Ok(TrainingJobStatus::Stopped),
        );
    }

    // Failed は status だけでなく error_message も使って組み立てるので、個別に検証する
    #[test]
    fn failed_carries_error_message_as_reason() {
        let response = pb::StreamProgressResponse {
            status: pb::TrainingStatus::Failed as i32,
            error_message: "CUDA out of memory".to_string(),
            ..valid_response()
        };
        let result = TrainingProcess::try_from(response).map(|process| process.status);
        assert_eq!(
            result,
            Ok(TrainingJobStatus::Failed {
                reason: "CUDA out of memory".to_string(),
            })
        );
    }

    // 異常系
    #[test]
    fn unspecified_is_rejected() {
        test_try_from(
            pb::TrainingStatus::Unspecified as i32,
            Err(TrainingConversionError::UnspecifiedJobStatusType),
        );
    }

    #[test]
    fn unknown_status_is_rejected() {
        test_try_from(99, Err(TrainingConversionError::UnknownTrainingStatus(99)));
    }
}

#[cfg(test)]
mod training_process_tests {
    use super::*;

    // 正常系
    #[test]
    fn valid_response_converts_to_training_process() {
        assert_eq!(
            TrainingProcess::try_from(valid_response()),
            Ok(TrainingProcess {
                model_stats: None,
                snapshots: Vec::new(),
                epoch: 1,
                train_loss: 0.5,
                val_loss: 0.4,
                status: TrainingJobStatus::Running,
                metrics: None,
                epoch_elapsed_time: Duration::from_millis(1000),
                total_elapsed_time: Duration::from_millis(2000),
                learning_rate: Some(0.001),
            })
        );
    }

    // epoch = 0(まだ 1 エポックも終わっていない)のときは、学習率は送られていないので None
    #[test]
    fn learning_rate_is_none_before_first_epoch() {
        let response = pb::StreamProgressResponse {
            epoch: 0,
            learning_rate: 0.0,
            ..valid_response()
        };
        assert_eq!(
            TrainingProcess::try_from(response).unwrap().learning_rate,
            None
        );
    }

    #[test]
    fn elapsed_ms_converts_to_duration() {
        let response = pb::StreamProgressResponse {
            epoch_elapsed_ms: 1_500,
            total_elapsed_ms: 90_000,
            ..valid_response()
        };
        let process = TrainingProcess::try_from(response).unwrap();
        assert_eq!(process.epoch_elapsed_time, Duration::from_secs_f64(1.5));
        assert_eq!(process.total_elapsed_time, Duration::from_secs(90));
    }
}

#[cfg(test)]
mod metrics_tests {
    use super::*;
    use pb::stream_progress_response::Metrics as PbMetrics;

    fn test_try_from(metrics: Option<PbMetrics>, expected: Option<Metrics>) {
        let response = pb::StreamProgressResponse {
            metrics,
            ..valid_response()
        };
        let result = TrainingProcess::try_from(response).map(|process| process.metrics);
        assert_eq!(result, Ok(expected));
    }

    // 正常系
    #[test]
    fn missing_metrics_stays_none() {
        test_try_from(None, None);
    }

    // 各フィールドに異なる値を入れて、フィールドの取り違えも検出できるようにする
    #[test]
    fn segmentation_metrics_converts_to_domain_segmentation() {
        test_try_from(
            Some(PbMetrics::Segmentation(pb::SegmentationMetrics {
                pixel_acc: 0.9,
                miou: 0.7,
                fw_iou: 0.8,
                mean_class_accuracy: 0.75,
                per_class_iou: vec![0.6, 0.8],
                confusion_matrix: vec![1, 0, 0, 1],
            })),
            Some(Metrics::Segmentation(SegmentationMetrics {
                pixel_accuracy: 0.9,
                miou: 0.7,
                fw_iou: 0.8,
                mean_class_accuracy: 0.75,
                per_class_iou: vec![0.6, 0.8],
                confusion_matrix: Some(vec![vec![1, 0], vec![0, 1]]),
            })),
        );
    }

    #[test]
    fn classification_metrics_converts_to_domain_classification() {
        test_try_from(
            Some(PbMetrics::Classification(pb::ClassificationMetrics {
                accuracy: 0.95,
                macro_f1: 0.85,
                per_class_accuracy: vec![0.9, 1.0],
            })),
            Some(Metrics::Classification(ClassificationMetrics {
                accuracy: 0.95,
                macro_f1: 0.85,
                per_class_accuracy: vec![0.9, 1.0],
            })),
        );
    }
}

#[cfg(test)]
mod stats_tests {
    use super::*;

    fn layer(grad_norm_mean: Option<f64>, weight_norm: f64) -> pb::LayerEpochStats {
        pb::LayerEpochStats {
            node_id: "conv".to_string(),
            grad_norm_mean,
            grad_norm_max: Some(2.0),
            weight_norm,
            update_ratio: None,
            nonfinite_batches: 1,
            distance_from_init: Some(0.25),
            cosine_to_init: Some(f64::INFINITY),
            distance_from_previous: None,
        }
    }

    // 未設定(DoubleValue なし)と NaN / Inf は None。値はフィールドを取り違えずに入る
    #[test]
    fn layer_stats_keep_missing_and_nonfinite_as_none() {
        let stats = LayerEpochStats::from(layer(Some(f64::NAN), 3.0));
        assert_eq!(
            stats,
            LayerEpochStats {
                node_id: "conv".to_string(),
                grad_norm_mean: None,
                grad_norm_max: Some(2.0),
                weight_norm: Some(3.0),
                update_ratio: None,
                nonfinite_batches: 1,
                distance_from_init: Some(0.25),
                cosine_to_init: None,
                distance_from_previous: None,
            }
        );
    }

    #[test]
    fn model_stats_and_snapshots_are_converted() {
        let response = pb::StreamProgressResponse {
            model_stats: Some(pb::ModelStats {
                layers: vec![layer(Some(0.5), 1.0)],
                parameters: vec![],
                channels: vec![pb::ChannelVector {
                    node_id: "conv".to_string(),
                    name: "weight".to_string(),
                    is_buffer: false,
                    reduction: pb::ChannelReduction::OutNorm as i32,
                    values: vec![1.0, 2.0],
                }],
                grad_norm_mean: Some(0.7),
                grad_norm_max: None,
            }),
            snapshots: vec![pb::WeightSnapshot {
                epoch: 0,
                is_init: true,
                is_fixed: true,
                is_best: false,
                precision: pb::SnapshotPrecision::Fp16 as i32,
                bytes: 42,
            }],
            ..valid_response()
        };
        let process = TrainingProcess::try_from(response).unwrap();
        let stats = process.model_stats.unwrap();
        assert_eq!(stats.layers[0].grad_norm_mean, Some(0.5));
        assert_eq!(stats.channels[0].reduction, ChannelReduction::OutNorm);
        assert_eq!(stats.grad_norm_mean, Some(0.7));
        assert_eq!(stats.grad_norm_max, None);
        assert_eq!(
            process.snapshots,
            vec![WeightSnapshot {
                epoch: 0,
                is_init: true,
                is_fixed: true,
                is_best: false,
                precision: SnapshotPrecision::Fp16,
                bytes: 42,
            }]
        );
    }

    #[test]
    fn unknown_snapshot_precision_is_rejected() {
        let response = pb::StreamProgressResponse {
            snapshots: vec![pb::WeightSnapshot {
                precision: 99,
                ..Default::default()
            }],
            ..valid_response()
        };
        assert_eq!(
            TrainingProcess::try_from(response),
            Err(TrainingConversionError::UnknownSnapshotPrecision(99))
        );
    }
}
