use entities::training::config::{FloatPrecision, Loss, Optimizer, SnapshotConfig, TrainingConfig};

// 学習再開で変えてよい項目だけを持つ入力(issue doc の「学習再開の設計方針」の表)。
// 固定項目(model_name / model_graph / data_spec / seed / データセット)は持たせず、ResumeTraining が DB の前回設定の値を使う。
// そのため、クライアントが固定項目を書き換えて送っても C++ には届かない。
// データセットも固定にしているのは、クライアントにパスを指定させないため(新規学習は StartTrainingConfig で ID を受け取る)。
#[derive(Debug, PartialEq, Clone)]
pub struct ResumeTrainingConfig {
    pub epoch: u32, // 合計エポック数
    pub batch: u32,
    pub device: String,
    pub optimizer: Optimizer, // 種類は前回と同じであること(execute で確認)
    pub loss: Loss,
    pub save_last_every: u32,
    // 再開で変えてよい。重みと optimizer の状態は fp32 で保存されるので、精度を変えても checkpoint はそのまま読める
    pub float_precision: FloatPrecision,
    // 再開で変えてよい(スナップショットは run ごとに記録する)
    pub snapshot: SnapshotConfig,
}

impl ResumeTrainingConfig {
    // 前回の設定に、変えてよい項目を上書きする
    pub(crate) fn apply_to(&self, saved: TrainingConfig) -> TrainingConfig {
        TrainingConfig {
            epoch: self.epoch,
            batch: self.batch,
            device: self.device.clone(),
            optimizer: self.optimizer.clone(),
            loss: self.loss.clone(),
            save_last_every: self.save_last_every,
            float_precision: self.float_precision,
            snapshot: self.snapshot,
            ..saved
        }
    }
}
