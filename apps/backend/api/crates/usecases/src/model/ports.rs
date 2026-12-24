use super::error::{FetchModelError, RemoveModelError, WeightAnalysisError};
use entities::{
    model::{
        AnalysisTarget, EpochValues, LandscapeOptions, LossLandscape, ModelHistory, ModelId,
        ModelSummary, WeightSnapshotList, WeightTrajectory,
    },
    training::{ChannelVector, LayerEpochStats, ParameterEpochStats, config::TrainingConfig},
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

// 層ごとの学習の状態(docs/issues/2026-12-16/層ごとの勾配ノルムと重みのノルムの記録.md の (A)〜(D))を読み出す。
// どれもエポックの順。同じエポックが複数の run にあれば後の run の値だけを返す。
// モデルがなければ FetchModelError::NotFound。記録がなければ空
pub trait ModelStatsProvider {
    // (A) 全エポック・全ノード
    fn fetch_layer_stats(
        &self,
        model_id: &ModelId,
    ) -> impl Future<Output = Result<Vec<EpochValues<LayerEpochStats>>, FetchModelError>> + Send;

    // (B) node_id が None なら全ノード
    fn fetch_parameter_stats(
        &self,
        model_id: &ModelId,
        node_id: Option<&str>,
    ) -> impl Future<Output = Result<Vec<EpochValues<ParameterEpochStats>>, FetchModelError>> + Send;

    // (C) 1 ノード分(全ノードだと大きくなりすぎるため)
    fn fetch_channel_vectors(
        &self,
        model_id: &ModelId,
        node_id: &str,
    ) -> impl Future<Output = Result<Vec<EpochValues<ChannelVector>>, FetchModelError>> + Send;

    // (D) 保存したスナップショットの一覧
    fn fetch_snapshots(
        &self,
        model_id: &ModelId,
    ) -> impl Future<Output = Result<WeightSnapshotList, FetchModelError>> + Send;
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

// 学習エンジン(C++)に、モデルの重みのスナップショットのファイルの削除を頼む。ファイルがなくても成功(冪等)
pub trait SnapshotFileRemover {
    fn remove_snapshot_files(
        &self,
        model_id: &ModelId,
    ) -> impl Future<Output = Result<(), RemoveModelError>> + Send;
}

// スナップショットの記録(weight_snapshots の行)を消す。(A)〜(C) の記録は学習の記録として残す
pub trait SnapshotRecordRemover {
    fn remove_snapshot_records(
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

// 重みのスナップショットからの解析を学習エンジン(C++)に頼む
// (docs/issues/2026-12-22/最適化軌跡と損失ランドスケープ.md)。スナップショットの置き場の規則は C++ だけが持つ
pub trait WeightAnalyzer {
    fn trajectory(
        &self,
        model_id: &ModelId,
        target: &AnalysisTarget,
    ) -> impl Future<Output = Result<WeightTrajectory, WeightAnalysisError>> + Send;

    // config: モデルの学習設定(データセット・loss・device・batch を使う)
    fn loss_landscape(
        &self,
        model_id: &ModelId,
        config: &TrainingConfig,
        target: &AnalysisTarget,
        options: &LandscapeOptions,
    ) -> impl Future<Output = Result<LossLandscape, WeightAnalysisError>> + Send;
}
