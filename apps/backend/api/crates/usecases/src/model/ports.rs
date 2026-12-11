use super::error::{FetchModelError, RemoveModelError};
use entities::{
    model::{ModelHistory, ModelId, ModelSummary},
    training::config::TrainingConfig,
};

// 学習済みモデルの一覧を読み出す(training_runs が 1 件もないモデルは含めない)
pub trait ModelSummaryProvider {
    fn fetch(&self) -> impl Future<Output = Result<Vec<ModelSummary>, FetchModelError>> + Send;
}

// モデルの最新の run の学習設定を読み出す
pub trait ModelTrainingConfigProvider {
    fn fetch(
        &self,
        model_id: &ModelId,
    ) -> impl Future<Output = Result<TrainingConfig, FetchModelError>> + Send;
}

// モデルの学習の記録(全 run のエポックごとの結果)を読み出す
pub trait ModelHistoryProvider {
    fn fetch_history(
        &self,
        model_id: &ModelId,
    ) -> impl Future<Output = Result<ModelHistory, FetchModelError>> + Send;
}

// その model_id のモデルが DB にあるかを確かめる(削除の前に 404 を判定するため)。なければ None
pub trait ModelFinder {
    fn find(
        &self,
        model_id: &ModelId,
    ) -> impl Future<Output = Result<Option<ModelId>, RemoveModelError>> + Send;
}

// 学習エンジン(C++)に、モデルの重みファイル(checkpoint)の削除を頼む。
// ファイル名の規則は C++ だけが持つので、渡すのは model_id だけ。ファイルがなくても成功(冪等)
pub trait WeightFileRemover {
    fn remove_weight_files(
        &self,
        model_id: &ModelId,
    ) -> impl Future<Output = Result<(), RemoveModelError>> + Send;
}

// モデルの DB の行(全 run の学習履歴と model の行)を 1 トランザクションで消す
pub trait ModelRecordRemover {
    fn remove_records(
        &self,
        model_id: &ModelId,
    ) -> impl Future<Output = Result<(), RemoveModelError>> + Send;
}
