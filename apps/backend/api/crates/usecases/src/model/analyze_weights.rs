use super::{
    error::WeightAnalysisError,
    ports::{ModelTrainingConfigProvider, WeightAnalyzer},
};
use entities::model::{AnalysisTarget, LandscapeOptions, LossLandscape, ModelId, WeightTrajectory};

// 最適化軌跡 (B) と損失ランドスケープ (A) を求める(docs/issues/2026-12-22/最適化軌跡と損失ランドスケープ.md)。
// 計算は学習エンジンが行う。地形には学習のデータセットと loss が要るので、DB の学習設定を一緒に送る
pub struct AnalyzeWeights<C, A> {
    config_provider: C,
    analyzer: A,
}

impl<C, A> AnalyzeWeights<C, A>
where
    C: ModelTrainingConfigProvider,
    A: WeightAnalyzer,
{
    pub fn new(config_provider: C, analyzer: A) -> Self {
        Self {
            config_provider,
            analyzer,
        }
    }

    pub async fn trajectory(
        &self,
        model_id: &ModelId,
        target: &AnalysisTarget,
    ) -> Result<WeightTrajectory, WeightAnalysisError> {
        // モデルがなければ 404 にする(エンジンに聞くと「スナップショットがない」と区別できない)
        self.config_provider.fetch(model_id).await?;
        self.analyzer.trajectory(model_id, target).await
    }

    pub async fn loss_landscape(
        &self,
        model_id: &ModelId,
        target: &AnalysisTarget,
        options: &LandscapeOptions,
    ) -> Result<LossLandscape, WeightAnalysisError> {
        let config = self.config_provider.fetch(model_id).await?;
        self.analyzer
            .loss_landscape(model_id, &config, target, options)
            .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::error::FetchModelError;
    use crate::test_support::gen_config;
    use entities::model::{LandscapeDirectionKind, TrajectoryPoint};
    use entities::training::config::TrainingConfig;
    use std::sync::Mutex;

    struct FakeConfig(Result<TrainingConfig, FetchModelError>);
    impl ModelTrainingConfigProvider for FakeConfig {
        async fn fetch(&self, _model_id: &ModelId) -> Result<TrainingConfig, FetchModelError> {
            self.0.clone()
        }
    }

    #[derive(Default)]
    struct FakeAnalyzer {
        calls: Mutex<Vec<String>>,
    }
    impl WeightAnalyzer for FakeAnalyzer {
        async fn trajectory(
            &self,
            model_id: &ModelId,
            target: &AnalysisTarget,
        ) -> Result<WeightTrajectory, WeightAnalysisError> {
            self.calls.lock().unwrap().push(format!(
                "trajectory:{}:{:?}",
                model_id.as_str(),
                target.node_id
            ));
            Ok(WeightTrajectory {
                center_epoch: 3,
                parameter_count: 10,
                points: vec![TrajectoryPoint {
                    epoch: 3,
                    x: 0.0,
                    y: 0.0,
                    z: 0.0,
                }],
                explained_variance_ratio: vec![],
            })
        }

        async fn loss_landscape(
            &self,
            model_id: &ModelId,
            config: &TrainingConfig,
            _target: &AnalysisTarget,
            options: &LandscapeOptions,
        ) -> Result<LossLandscape, WeightAnalysisError> {
            self.calls.lock().unwrap().push(format!(
                "landscape:{}:{}:{}",
                model_id.as_str(),
                config.dataset_path,
                options.grid_size()
            ));
            Ok(LossLandscape {
                center_epoch: 3,
                parameter_count: 10,
                direction_kind: LandscapeDirectionKind::Random,
                xs: vec![],
                ys: vec![],
                losses: vec![],
                grad_x: vec![],
                grad_y: vec![],
                trajectory: vec![],
                explained_variance_ratio: vec![],
            })
        }
    }

    #[tokio::test]
    async fn trajectory_asks_engine_when_model_exists() {
        let usecase = AnalyzeWeights::new(FakeConfig(Ok(gen_config())), FakeAnalyzer::default());
        let target = AnalysisTarget {
            node_id: Some("conv1".to_string()),
            center_epoch: None,
        };
        let result = usecase
            .trajectory(&ModelId::new("m").unwrap(), &target)
            .await
            .unwrap();
        assert_eq!(result.center_epoch, 3);
        assert_eq!(
            *usecase.analyzer.calls.lock().unwrap(),
            vec!["trajectory:m:Some(\"conv1\")".to_string()]
        );
    }

    #[tokio::test]
    async fn landscape_sends_stored_training_config() {
        let usecase = AnalyzeWeights::new(FakeConfig(Ok(gen_config())), FakeAnalyzer::default());
        let options = LandscapeOptions::new(5, 1, 1.0).unwrap();
        usecase
            .loss_landscape(
                &ModelId::new("m").unwrap(),
                &AnalysisTarget::default(),
                &options,
            )
            .await
            .unwrap();
        assert_eq!(
            *usecase.analyzer.calls.lock().unwrap(),
            vec!["landscape:m:/datasets/dataset-1:5".to_string()]
        );
    }

    #[tokio::test]
    async fn unknown_model_is_not_found_and_engine_is_not_asked() {
        let usecase = AnalyzeWeights::new(
            FakeConfig(Err(FetchModelError::NotFound("m".to_string()))),
            FakeAnalyzer::default(),
        );
        let result = usecase
            .trajectory(&ModelId::new("m").unwrap(), &AnalysisTarget::default())
            .await;
        assert_eq!(
            result,
            Err(WeightAnalysisError::Fetch(FetchModelError::NotFound(
                "m".to_string()
            )))
        );
        assert!(usecase.analyzer.calls.lock().unwrap().is_empty());
    }
}
