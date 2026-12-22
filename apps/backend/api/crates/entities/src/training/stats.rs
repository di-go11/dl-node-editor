// 層(ノード)ごとの学習の状態と、重みのスナップショットの記録。
// docs/issues/2026-12-16/層ごとの勾配ノルムと重みのノルムの記録.md の (A)〜(D)。training.proto の ModelStats / WeightSnapshot と対応する。
//
// 値がない(勾配がない・初期の重みが分からない など)ものは None。
// 重みや勾配が NaN / Inf になった値も None にする(DB・JSON に NaN を入れないため。NaN の発生は nonfinite_batches で分かる)。

/// (A) ノード 1 つの値。パラメータを持つノードだけ
#[derive(Debug, Clone, PartialEq)]
pub struct LayerEpochStats {
    pub node_id: String,
    /// バッチごとの ‖∇θ_n‖₂ の平均(NaN / Inf のバッチを除く)
    pub grad_norm_mean: Option<f64>,
    pub grad_norm_max: Option<f64>,
    /// エポックの終わりの ‖θ_n‖₂
    pub weight_norm: Option<f64>,
    /// 最後のバッチの ‖Δθ_n‖₂ / ‖θ_n‖₂
    pub update_ratio: Option<f64>,
    /// 勾配に NaN / Inf があったバッチの数
    pub nonfinite_batches: u32,
    /// ‖θ_n − θ_n(0)‖₂ / ‖θ_n(0)‖₂
    pub distance_from_init: Option<f64>,
    pub cosine_to_init: Option<f64>,
    /// ‖θ_n − θ_n(前のエポック)‖₂ / ‖θ_n(前のエポック)‖₂
    pub distance_from_previous: Option<f64>,
}

/// (B) パラメータ・buffer 1 つの要約
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterEpochStats {
    pub node_id: String,
    /// weight / bias / running_mean / running_var など
    pub name: String,
    pub is_buffer: bool,
    pub shape: Vec<i64>,
    pub numel: u64,
    pub l2_norm: Option<f64>,
    pub mean: Option<f64>,
    pub std: Option<f64>,
    pub min: Option<f64>,
    pub max: Option<f64>,
    /// |x| < 1e-3 の割合
    pub near_zero_ratio: Option<f64>,
    /// [min, max] を等分した区間ごとの個数。min / max が NaN / Inf なら空
    pub histogram: Vec<u64>,
}

/// (C) のベクトルの作り方
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelReduction {
    /// 1 次元の値そのもの(bias、BN の γ・β・running_mean・running_var)
    Values,
    /// 2 次元以上の、出力チャネルごとの L2 ノルム(Conv / Linear の weight)
    OutNorm,
}

/// (C) パラメータ・buffer 1 つの、チャネルごとのベクトル
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelVector {
    pub node_id: String,
    pub name: String,
    pub is_buffer: bool,
    pub reduction: ChannelReduction,
    /// NaN / Inf の要素も含めてそのまま(DB には float32 のバイト列で入れる)
    pub values: Vec<f32>,
}

/// 1 エポック分の層ごとの学習の状態
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ModelStats {
    /// 層の並び順(グラフのノードの順)
    pub layers: Vec<LayerEpochStats>,
    pub parameters: Vec<ParameterEpochStats>,
    pub channels: Vec<ChannelVector>,
    /// モデル全体の ‖∇θ‖₂ のバッチ平均・最大
    pub grad_norm_mean: Option<f64>,
    pub grad_norm_max: Option<f64>,
}

/// (D) 保存したスナップショット 1 つ
#[derive(Debug, Clone, PartialEq)]
pub struct WeightSnapshot {
    /// 終了したエポック数。学習開始前の初期の重みは 0
    pub epoch: u32,
    pub is_init: bool,
    pub is_fixed: bool,
    pub is_best: bool,
    pub precision: super::config::SnapshotPrecision,
    /// ファイルの大きさ
    pub bytes: u64,
}

/// 有限の値だけを Some にする(NaN / Inf は None)
pub fn finite(value: f64) -> Option<f64> {
    value.is_finite().then_some(value)
}
