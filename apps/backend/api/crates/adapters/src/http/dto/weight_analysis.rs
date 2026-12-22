// 最適化軌跡と損失ランドスケープの HTTP の形(docs/issues/2026-12-22/最適化軌跡と損失ランドスケープ.md)
use entities::model::{
    AnalysisTarget, LandscapeDirectionKind, LandscapeOptions, LandscapeOptionsError, LossLandscape,
    TrajectoryPoint, WeightTrajectory,
};
use serde::{Deserialize, Serialize};

// GET /models/{id}/weight-trajectory のクエリ
#[derive(Debug, Deserialize, Default)]
pub struct WeightTrajectoryQueryDto {
    // 省略・空ならモデル全体
    pub node_id: Option<String>,
    // 省略なら最後のスナップショット
    pub center_epoch: Option<u32>,
}

impl WeightTrajectoryQueryDto {
    pub fn target(&self) -> AnalysisTarget {
        target_of(&self.node_id, self.center_epoch)
    }
}

// POST /models/{id}/loss-landscape の本文。省略した値は既定値
#[derive(Debug, Deserialize, Default)]
pub struct LossLandscapeRequestDto {
    pub node_id: Option<String>,
    pub center_epoch: Option<u32>,
    pub grid_size: Option<u32>,
    pub batch_count: Option<u32>,
    pub range_scale: Option<f64>,
}

impl LossLandscapeRequestDto {
    pub fn target(&self) -> AnalysisTarget {
        target_of(&self.node_id, self.center_epoch)
    }

    pub fn options(&self) -> Result<LandscapeOptions, LandscapeOptionsError> {
        LandscapeOptions::new(
            self.grid_size
                .unwrap_or(LandscapeOptions::DEFAULT_GRID_SIZE),
            self.batch_count
                .unwrap_or(LandscapeOptions::DEFAULT_BATCH_COUNT),
            self.range_scale
                .unwrap_or(LandscapeOptions::DEFAULT_RANGE_SCALE),
        )
    }
}

fn target_of(node_id: &Option<String>, center_epoch: Option<u32>) -> AnalysisTarget {
    AnalysisTarget {
        node_id: node_id.clone().filter(|id| !id.is_empty()),
        center_epoch,
    }
}

#[derive(Debug, Serialize, PartialEq)]
pub struct TrajectoryPointDto {
    pub epoch: u32,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

impl From<TrajectoryPoint> for TrajectoryPointDto {
    fn from(p: TrajectoryPoint) -> Self {
        Self {
            epoch: p.epoch,
            x: p.x,
            y: p.y,
            z: p.z,
        }
    }
}

#[derive(Debug, Serialize)]
pub struct WeightTrajectoryDto {
    pub model_id: String,
    pub node_id: Option<String>,
    pub center_epoch: u32,
    pub parameter_count: u64,
    pub points: Vec<TrajectoryPointDto>,
    pub explained_variance_ratio: Vec<f64>,
}

impl WeightTrajectoryDto {
    pub fn new(model_id: String, node_id: Option<String>, trajectory: WeightTrajectory) -> Self {
        Self {
            model_id,
            node_id,
            center_epoch: trajectory.center_epoch,
            parameter_count: trajectory.parameter_count,
            points: trajectory.points.into_iter().map(Into::into).collect(),
            explained_variance_ratio: trajectory.explained_variance_ratio,
        }
    }
}

#[derive(Debug, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum LandscapeDirectionKindDto {
    Pca,
    Random,
}

// 格子の値は行 = ys、列 = xs の 2 次元の配列で返す(グラフの描画にそのまま使える形)
#[derive(Debug, Serialize)]
pub struct LossLandscapeDto {
    pub model_id: String,
    pub node_id: Option<String>,
    pub center_epoch: u32,
    pub parameter_count: u64,
    pub direction_kind: LandscapeDirectionKindDto,
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub losses: Vec<Vec<f64>>,
    pub grad_x: Vec<Vec<f64>>,
    pub grad_y: Vec<Vec<f64>>,
    pub trajectory: Vec<TrajectoryPointDto>,
    pub explained_variance_ratio: Vec<f64>,
}

fn rows(values: Vec<f64>, width: usize) -> Vec<Vec<f64>> {
    if width == 0 {
        return Vec::new();
    }
    values.chunks(width).map(<[f64]>::to_vec).collect()
}

impl LossLandscapeDto {
    pub fn new(model_id: String, node_id: Option<String>, landscape: LossLandscape) -> Self {
        let width = landscape.xs.len();
        Self {
            model_id,
            node_id,
            center_epoch: landscape.center_epoch,
            parameter_count: landscape.parameter_count,
            direction_kind: match landscape.direction_kind {
                LandscapeDirectionKind::Pca => LandscapeDirectionKindDto::Pca,
                LandscapeDirectionKind::Random => LandscapeDirectionKindDto::Random,
            },
            losses: rows(landscape.losses, width),
            grad_x: rows(landscape.grad_x, width),
            grad_y: rows(landscape.grad_y, width),
            xs: landscape.xs,
            ys: landscape.ys,
            trajectory: landscape.trajectory.into_iter().map(Into::into).collect(),
            explained_variance_ratio: landscape.explained_variance_ratio,
        }
    }
}

// 解析を断ったときの本文。message は学習エンジンが返した理由(画面にそのまま出す)
#[derive(Debug, Serialize)]
pub struct WeightAnalysisErrorDto {
    pub error: WeightAnalysisErrorCode,
    pub message: String,
}

#[derive(Debug, Serialize, Clone, Copy, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum WeightAnalysisErrorCode {
    // 学習中、またはほかの解析を実行中
    EngineBusy,
    // スナップショットがない・指定のエポックやノードがない など
    AnalysisUnavailable,
    // 値が範囲の外など
    InvalidRequest,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_node_id_means_whole_model() {
        let query = WeightTrajectoryQueryDto {
            node_id: Some(String::new()),
            center_epoch: Some(3),
        };
        assert_eq!(
            query.target(),
            AnalysisTarget {
                node_id: None,
                center_epoch: Some(3)
            }
        );
    }

    #[test]
    fn landscape_options_use_defaults() {
        let options = LossLandscapeRequestDto::default().options().unwrap();
        assert_eq!(options.grid_size(), LandscapeOptions::DEFAULT_GRID_SIZE);
        assert_eq!(options.batch_count(), LandscapeOptions::DEFAULT_BATCH_COUNT);
        assert_eq!(options.range_scale(), LandscapeOptions::DEFAULT_RANGE_SCALE);
        let bad = LossLandscapeRequestDto {
            grid_size: Some(4),
            ..Default::default()
        };
        assert!(bad.options().is_err());
    }

    #[test]
    fn landscape_grid_is_split_into_rows() {
        let dto = LossLandscapeDto::new(
            "m".to_string(),
            None,
            LossLandscape {
                center_epoch: 1,
                parameter_count: 2,
                direction_kind: LandscapeDirectionKind::Pca,
                xs: vec![-1.0, 0.0, 1.0],
                ys: vec![-1.0, 1.0],
                losses: vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
                grad_x: vec![0.0; 6],
                grad_y: vec![0.0; 6],
                trajectory: vec![],
                explained_variance_ratio: vec![0.7, 0.2],
            },
        );
        assert_eq!(dto.losses, vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]]);
        let json = serde_json::to_value(&dto).unwrap();
        assert_eq!(json["direction_kind"], "pca");
    }
}
