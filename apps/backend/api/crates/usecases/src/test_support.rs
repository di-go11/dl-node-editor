// テストで使う値(複数のユースケースのテストで共有する)
use entities::model::layer::{Conv2DSpec, NodeSpec};
use entities::model::{ModelGraph, Node, NodeInput, PortRef};
use entities::training::config::{
    DataSpec, ImageAnnotationConfig, ImageSpec, ImageTaskSpec, Loss, Optimizer, PascalVocConfig,
    SegmentationSpec, TrainingConfig,
};

pub(crate) fn gen_config() -> TrainingConfig {
    TrainingConfig {
        snapshot: Default::default(),
        float_precision: entities::training::config::FloatPrecision::Fp32,
        lr_scheduler: entities::training::config::LearningRateScheduler::none(),
        model_name: "test_model".to_string(),
        model_graph: ModelGraph {
            nodes: vec![Node {
                id: "conv1".to_string(),
                spec: NodeSpec::Conv2D(Conv2DSpec {
                    in_channels: 3,
                    out_channels: 21,
                    kernel_size: 1,
                    stride: 1,
                    padding: 0,
                    dilation: 1,
                }),
                inputs: vec![NodeInput {
                    port: "x".to_string(),
                    source: None,
                }],
            }],
            outputs: vec![PortRef {
                node_id: "conv1".to_string(),
                port: "y".to_string(),
            }],
        },
        epoch: 10,
        batch: 2,
        device: "cpu".to_string(),
        dataset_path: "/datasets/dataset-1".to_string(),
        optimizer: Optimizer::Adam {
            learning_rate: 1e-3,
            weight_decay: 0.0,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        },
        loss: Loss::CrossEntropy {
            class_weights: vec![],
        },
        seed: Some(42),
        data_spec: DataSpec::Image(ImageSpec {
            input_width: 256,
            input_height: 256,
            image_task_spec: ImageTaskSpec::Segmentation(SegmentationSpec {
                ignore_index: 255,
                ignore_color: None,
            }),
            image_annotation_config: ImageAnnotationConfig::PascalVoc(PascalVocConfig {
                include_difficult: false,
            }),
        }),
        save_last_every: 1,
    }
}
