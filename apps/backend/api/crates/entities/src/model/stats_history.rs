use crate::training::WeightSnapshot;

/// 1 エポック分の、層ごとの値の並び(layer-stats / parameter-stats / channel-vectors の API で使う)。
/// エポック番号は「学習の記録」と同じく再開をまたいで続き、同じ番号が複数の run にあれば後の run の値だけを返す
#[derive(Debug, Clone, PartialEq)]
pub struct EpochValues<T> {
    /// 終了したエポック数(1 始まり)
    pub epoch: u32,
    /// 記録した順(層の並び順)
    pub values: Vec<T>,
}

/// モデルの重みのスナップショットの一覧
#[derive(Debug, Clone, PartialEq)]
pub struct WeightSnapshotList {
    /// エポックの順
    pub snapshots: Vec<WeightSnapshot>,
    /// ファイルの大きさの合計
    pub total_bytes: u64,
}
