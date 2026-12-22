// 最適化軌跡と損失ランドスケープ(docs/issues/2026-12-22/最適化軌跡と損失ランドスケープ.md)。
// どちらも学習中に保存した重みのスナップショットから、学習エンジン(C++)が計算する

// 解析の対象。node_id が None ならモデル全体
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct AnalysisTarget {
    pub node_id: Option<String>,
    // 中心にするスナップショットのエポック。None なら最後のスナップショット
    pub center_epoch: Option<u32>,
}

// 中心のスナップショットからのずれを、主成分の方向に射影した座標
#[derive(Debug, Clone, PartialEq)]
pub struct TrajectoryPoint {
    pub epoch: u32,
    pub x: f64,
    pub y: f64,
    pub z: f64,
}

// (B) 最適化軌跡
#[derive(Debug, Clone, PartialEq)]
pub struct WeightTrajectory {
    pub center_epoch: u32,
    pub parameter_count: u64,
    pub points: Vec<TrajectoryPoint>,
    pub explained_variance_ratio: Vec<f64>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LandscapeDirectionKind {
    // 軌跡の主成分 1・2
    Pca,
    // スナップショットが足りないときの乱数の方向
    Random,
}

// 地形の格子の大きさ・使う検証データの量・描く範囲
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LandscapeOptions {
    grid_size: u32,
    batch_count: u32,
    range_scale: f64,
}

#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum LandscapeOptionsError {
    #[error("grid_size must be an odd number from 3 to 41: {0}")]
    GridSize(u32),
    #[error("batch_count must be from 1 to 32: {0}")]
    BatchCount(u32),
    #[error("range_scale must be greater than 0 and at most 10")]
    RangeScale,
}

impl LandscapeOptions {
    pub const DEFAULT_GRID_SIZE: u32 = 15;
    pub const DEFAULT_BATCH_COUNT: u32 = 4;
    pub const DEFAULT_RANGE_SCALE: f64 = 1.25;

    pub fn new(
        grid_size: u32,
        batch_count: u32,
        range_scale: f64,
    ) -> Result<Self, LandscapeOptionsError> {
        if !(3..=41).contains(&grid_size) || grid_size % 2 == 0 {
            return Err(LandscapeOptionsError::GridSize(grid_size));
        }
        if !(1..=32).contains(&batch_count) {
            return Err(LandscapeOptionsError::BatchCount(batch_count));
        }
        if !(range_scale > 0.0 && range_scale <= 10.0) {
            return Err(LandscapeOptionsError::RangeScale);
        }
        Ok(Self {
            grid_size,
            batch_count,
            range_scale,
        })
    }

    pub fn grid_size(&self) -> u32 {
        self.grid_size
    }
    pub fn batch_count(&self) -> u32 {
        self.batch_count
    }
    pub fn range_scale(&self) -> f64 {
        self.range_scale
    }
}

// (A) 損失ランドスケープ。losses・grad_x・grad_y は行 = ys、列 = xs(losses[iy * xs.len() + ix])
#[derive(Debug, Clone, PartialEq)]
pub struct LossLandscape {
    pub center_epoch: u32,
    pub parameter_count: u64,
    pub direction_kind: LandscapeDirectionKind,
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub losses: Vec<f64>,
    // −∇L・d1、−∇L・d2(下り坂の向きの成分)
    pub grad_x: Vec<f64>,
    pub grad_y: Vec<f64>,
    // 面に射影した軌跡(Pca のときだけ。z は 0)
    pub trajectory: Vec<TrajectoryPoint>,
    pub explained_variance_ratio: Vec<f64>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn options_accept_odd_grid_in_range() {
        assert!(LandscapeOptions::new(3, 1, 0.5).is_ok());
        assert!(LandscapeOptions::new(41, 32, 10.0).is_ok());
    }

    #[test]
    fn options_reject_out_of_range() {
        assert_eq!(
            LandscapeOptions::new(14, 4, 1.0),
            Err(LandscapeOptionsError::GridSize(14))
        );
        assert_eq!(
            LandscapeOptions::new(43, 4, 1.0),
            Err(LandscapeOptionsError::GridSize(43))
        );
        assert_eq!(
            LandscapeOptions::new(15, 0, 1.0),
            Err(LandscapeOptionsError::BatchCount(0))
        );
        assert_eq!(
            LandscapeOptions::new(15, 4, 0.0),
            Err(LandscapeOptionsError::RangeScale)
        );
        assert_eq!(
            LandscapeOptions::new(15, 4, f64::NAN),
            Err(LandscapeOptionsError::RangeScale)
        );
    }
}
