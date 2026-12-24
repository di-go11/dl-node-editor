use crate::pb::training::v1::{self as training_pb};

use entities::training::config::TrainingConfig;
use entities::training::config::{
    FloatPrecision, LearningRateScheduler, LearningRateSchedulerConfig, LearningRateUpdateInterval,
    Loss, Optimizer, SnapshotConfig, SnapshotPolicy, SnapshotPrecision,
};
use entities::training::JobId;

use crate::pb::training::v1::learning_rate_scheduler_config::Config as SchedulerConfig;
use crate::pb::training::v1::optimizer_config::Config as OptimizerConfig;

use crate::pb::training::v1::loss_config::Config as LossConfig;

// StopTrainingRequestをJobIdから生成するためのトレイト実装
impl From<&JobId> for training_pb::StopTrainingRequest {
    fn from(value: &JobId) -> Self {
        training_pb::StopTrainingRequest {
            job_id: value.as_str().to_string(),
        }
    }
}

// TrainingConfig関連のドメインをprotoに変換するためのトレイト実装
impl From<&TrainingConfig> for training_pb::StartTrainingRequest {
    fn from(value: &TrainingConfig) -> Self {
        training_pb::StartTrainingRequest {
            model_name: value.model_name.clone(),
            model_graph: Some((&value.model_graph).into()),
            optimizer: Some((&value.optimizer).into()),
            loss: Some((&value.loss).into()),
            epoch: value.epoch,
            batch: value.batch,
            dataset_path: value.dataset_path.clone(),
            device: value.device.clone(),
            data_spec: Some((&value.data_spec).into()),
            save_last_every: value.save_last_every,
            // proto 側は Seed で包んで「未指定」と 0 を区別するので、Some の中身だけ包む
            seed: value.seed.map(|v| training_pb::Seed { value: v }),
            model_id: String::new(),
            resume: false,
            // 再開でも保存した設定をそのまま送る(送らないと再開後が none になり、学習率が optimizer の値に跳ね上がる)
            lr_scheduler: Some((&value.lr_scheduler).into()),
            // 再開でも今回の要求の精度を送る(再開で精度を変えてよい)
            float_precision: training_pb::FloatPrecision::from(value.float_precision) as i32,
            // 再開でも今回の要求の設定を送る(再開で変えてよい)
            snapshot: Some(value.snapshot.into()),
        }
    }
}

// スナップショットの設定のドメインを proto に変換する
impl From<SnapshotConfig> for training_pb::SnapshotConfig {
    fn from(value: SnapshotConfig) -> Self {
        let policy = match value.policy {
            SnapshotPolicy::Fixed => training_pb::SnapshotPolicy::Fixed,
            SnapshotPolicy::None => training_pb::SnapshotPolicy::None,
            SnapshotPolicy::FixedAndBest => training_pb::SnapshotPolicy::FixedAndBest,
        };
        training_pb::SnapshotConfig {
            policy: policy as i32,
            precision: training_pb::SnapshotPrecision::from(value.precision) as i32,
            best_min_interval: value.best_min_interval,
        }
    }
}

impl From<SnapshotPrecision> for training_pb::SnapshotPrecision {
    fn from(value: SnapshotPrecision) -> Self {
        match value {
            SnapshotPrecision::Fp32 => training_pb::SnapshotPrecision::Fp32,
            SnapshotPrecision::Fp16 => training_pb::SnapshotPrecision::Fp16,
        }
    }
}

// 計算精度のドメインを proto に変換する
impl From<FloatPrecision> for training_pb::FloatPrecision {
    fn from(value: FloatPrecision) -> Self {
        match value {
            FloatPrecision::Fp32 => training_pb::FloatPrecision::Fp32,
            FloatPrecision::Bf16 => training_pb::FloatPrecision::Bf16,
        }
    }
}

// 学習率スケジューラのドメインを proto に変換する
impl From<&LearningRateScheduler> for training_pb::LearningRateSchedulerConfig {
    fn from(value: &LearningRateScheduler) -> Self {
        let config = match &value.scheduler {
            LearningRateSchedulerConfig::None => {
                SchedulerConfig::None(training_pb::NoneSchedulerConfig {})
            }
            LearningRateSchedulerConfig::Poly { power } => {
                SchedulerConfig::Poly(training_pb::PolySchedulerConfig { power: *power })
            }
            LearningRateSchedulerConfig::Cosine { min_lr } => {
                SchedulerConfig::Cosine(training_pb::CosineSchedulerConfig { min_lr: *min_lr })
            }
            LearningRateSchedulerConfig::Step { step_size, gamma } => {
                SchedulerConfig::Step(training_pb::StepSchedulerConfig {
                    step_size: *step_size,
                    gamma: *gamma,
                })
            }
        };
        let update_interval = match value.update_interval {
            LearningRateUpdateInterval::PerBatch => {
                training_pb::LearningRateUpdateInterval::PerBatch
            }
            LearningRateUpdateInterval::PerEpoch => {
                training_pb::LearningRateUpdateInterval::PerEpoch
            }
        };
        training_pb::LearningRateSchedulerConfig {
            config: Some(config),
            update_interval: update_interval as i32,
            warmup_epochs: value.warmup_epochs,
        }
    }
}

// Optimizer関連のドメインをprotoに変換するためのトレイト実装
impl From<&Optimizer> for training_pb::OptimizerConfig {
    fn from(value: &Optimizer) -> Self {
        match value {
            Optimizer::Adam {
                learning_rate,
                weight_decay,
                beta1,
                beta2,
                eps,
            } => training_pb::OptimizerConfig {
                // 学習率は種類によらず OptimizerConfig の直下(学習率スケジューラの基準にも使う)
                learning_rate: *learning_rate, // コピーするために*で参照外しをする。
                config: Some(OptimizerConfig::Adam(training_pb::AdamConfig {
                    weight_decay: *weight_decay,
                    beta1: *beta1,
                    beta2: *beta2,
                    eps: *eps,
                })),
            },
            Optimizer::AdamW {
                learning_rate,
                weight_decay,
                beta1,
                beta2,
            } => training_pb::OptimizerConfig {
                learning_rate: *learning_rate,
                config: Some(OptimizerConfig::AdamW(training_pb::AdamWConfig {
                    weight_decay: *weight_decay,
                    beta1: *beta1,
                    beta2: *beta2,
                })),
            },
            Optimizer::Sgd {
                learning_rate,
                weight_decay,
                momentum,
                nesterov,
            } => training_pb::OptimizerConfig {
                learning_rate: *learning_rate,
                config: Some(OptimizerConfig::Sgd(training_pb::SgdConfig {
                    weight_decay: *weight_decay,
                    momentum: *momentum,
                    nesterov: *nesterov,
                })),
            },
        }
    }
}

// Loss関連のドメインをprotoに変換するためのトレイト実装
impl From<&Loss> for training_pb::LossConfig {
    fn from(value: &Loss) -> Self {
        match value {
            Loss::CrossEntropy { class_weights } => training_pb::LossConfig {
                config: Some(LossConfig::CrossEntropy(training_pb::CrossEntropyConfig {
                    class_weights: class_weights.clone(),
                })),
            },
            Loss::Mse => training_pb::LossConfig {
                config: Some(LossConfig::Mse(training_pb::MseLossConfig {})),
            },
            Loss::Dice { excluded_classes } => training_pb::LossConfig {
                config: Some(LossConfig::Dice(training_pb::DiceLossConfig {
                    excluded_classes: excluded_classes.clone(),
                })),
            },
            Loss::Focal {
                gamma,
                alpha,
                class_alpha,
            } => training_pb::LossConfig {
                config: Some(LossConfig::Focal(training_pb::FocalLossConfig {
                    gamma: *gamma,
                    alpha: *alpha,
                    class_alpha: class_alpha.clone(),
                })),
            },
            Loss::Combo {
                alpha,
                excluded_classes,
            } => training_pb::LossConfig {
                config: Some(LossConfig::Combo(training_pb::ComboLossConfig {
                    alpha: *alpha,
                    excluded_classes: excluded_classes.clone(),
                })),
            },
            Loss::Boundary => training_pb::LossConfig {
                config: Some(LossConfig::Boundary(training_pb::BoundaryLossConfig {})),
            },
        }
    }
}
