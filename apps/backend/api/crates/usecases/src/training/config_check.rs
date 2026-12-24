use entities::training::config::{DataSpec, TrainingConfig};
use entities::validation::ConfigViolation;

use super::error::ModelGraphValidatorError;
use super::ports::ModelGraphValidator;
use crate::dataset::ports::DatasetClassLister;

// 学習開始前の設定の確認(新規学習と整合性チェックで共通)。
//   1. 値の範囲(entities の TrainingConfig::validate)
//   2. グラフの構造と形(C++ の ValidateModelGraph)
//   3. 損失のクラスごとの値の数と添字(クラス数は C++ の ListDatasetClasses で数える)
// の違反を 1 つの一覧にまとめる(docs/issues/2026-11-26/学習設定の検証をRustに集める.md の段階 3)。
#[derive(Debug, PartialEq)]
pub(crate) enum ConfigCheckError {
    // 違反があった(値とグラフの両方を含む)
    Invalid(Vec<ConfigViolation>),
    // C++ での確認ができなかった
    GraphCheckFailed(ModelGraphValidatorError),
}

// C++ はグラフを受け取るときに、層のパラメータと data_spec の値も確かめて、不正なら依頼ごと拒否する
// (違反の一覧ではなく INVALID_ARGUMENT になる)。その場合は C++ を呼ばず、値の違反だけを返す。
// 利用者が値を直して送り直すと、次はグラフの違反が返る。
fn blocks_graph_check(violation: &ConfigViolation) -> bool {
    violation.field.starts_with("model_graph.") || violation.field.starts_with("data_spec.")
}

// 損失のクラスごとの値は、値の範囲の違反があればクラス数と照合しない(同じ欄に違反が重なるため)。
// data_spec の違反があるときも照合しない(形式が決まらないとクラスの数え方が決まらない)
fn blocks_class_check(violation: &ConfigViolation) -> bool {
    violation.field.starts_with("loss.") || violation.field.starts_with("data_spec.")
}

pub(crate) async fn check_training_config<M: ModelGraphValidator + DatasetClassLister>(
    config: &TrainingConfig,
    validator: &M,
) -> Result<(), ConfigCheckError> {
    let mut violations = config.validate().err().unwrap_or_default();

    if !violations.iter().any(blocks_graph_check) {
        let graph_violations = validator
            .validate_model_graph(&config.model_graph, &config.data_spec, &config.dataset_path)
            .await
            .map_err(ConfigCheckError::GraphCheckFailed)?;
        violations.extend(graph_violations);
    }

    // 損失のクラスごとの値(docs/issues/2026-12-23/損失のクラスごとの重みと除外.md)。
    // 使わない設定ではデータセットを読まない(いままでと同じ呼び出しで済ませる)
    if config.loss.uses_class_settings() && !violations.iter().any(blocks_class_check) {
        let DataSpec::Image(image) = &config.data_spec;
        let classes = validator
            .list_classes(&image.image_annotation_config, &config.dataset_path)
            .await
            .map_err(|e| ConfigCheckError::GraphCheckFailed(e.into()))?;
        violations.extend(config.loss.validate_classes(classes.len()));
    }

    if violations.is_empty() {
        Ok(())
    } else {
        Err(ConfigCheckError::Invalid(violations))
    }
}
