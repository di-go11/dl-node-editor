use super::handler::{
    compute_loss_landscape, get_capabilities, get_channel_vectors, get_layer_stats,
    get_model_config, get_model_history, get_model_lists, get_parameter_stats, get_snapshots,
    get_training_process, get_training_status, get_weight_trajectory, read_dataset_classes,
    read_summary_datasets, remove_model, remove_snapshots, resume_training, start_training,
    stop_training, stream_training_process, upload_dataset, validate_training,
};

use super::config::HttpConfig;
use super::state::AppState;
use axum::{
    extract::DefaultBodyLimit,
    routing::{delete, get, post},
    Router,
};
use usecases::{
    capabilities::CapabilityProvider,
    dataset::{
        dataset_id_generator::DatasetIdGenerator,
        ports::{
            DatasetClassLister, DatasetFinder, DatasetLayoutChecker, DatasetReader,
            DatasetRegister, DatasetSaver,
        },
    },
    model::ports::{
        ModelFinder, ModelHistoryProvider, ModelRecordRemover, ModelStatsProvider,
        ModelSummaryProvider, ModelTrainingConfigProvider, SnapshotFileRemover,
        SnapshotRecordRemover, WeightAnalyzer, WeightFileRemover,
    },
    training::{
        ModelGraphValidator, ModelIdGenerator, ProgressRecordingScheduler,
        TrainingProgressProvider, TrainingProgressRecorder, TrainingRecordReader, TrainingResumer,
        TrainingRunRegistar, TrainingStarter, TrainingStopper,
    },
};

pub fn router<C, S, R, G, K, V, P, T, D, MSummary, MConfig, DG, DS, DR, DRD, WR, WA>(
    state: AppState<C, S, R, G, K, V, P, T, D, MSummary, MConfig, DG, DS, DR, DRD, WR, WA>,
    config: HttpConfig,
) -> Router
where
    C: CapabilityProvider + Send + Sync + 'static,
    // S は新規学習(StartTraining)と学習再開(ResumeTraining)で共有する
    // 学習開始前のグラフの検証(ModelGraphValidator)にも使う(StartTraining と ValidateTrainingConfig)
    // データセットのクラスの一覧(DatasetClassLister)も、同じ C++ への依頼なので S に持たせる
    S: TrainingStarter
        + TrainingResumer
        + ModelGraphValidator
        + DatasetClassLister
        + Send
        + Sync
        + 'static,
    R: TrainingRunRegistar + Send + Sync + 'static,
    G: ModelIdGenerator + Send + Sync + 'static,
    K: ProgressRecordingScheduler + Send + Sync + 'static,
    V: TrainingRecordReader + Send + Sync + 'static,
    P: TrainingProgressProvider + Send + Sync + 'static,
    T: TrainingStopper + Send + Sync + 'static,
    D: TrainingProgressRecorder
        + TrainingRecordReader
        + TrainingRunRegistar
        + Send
        + Sync
        + 'static,
    // 一覧と学習の記録(履歴)の読み出し
    // 削除のときのモデルの検索(ModelFinder)と DB の行の削除(ModelRecordRemover)にも使う。
    // 層ごとの学習の状態とスナップショットの記録の読み出し・削除にも使う
    MSummary: ModelSummaryProvider
        + ModelHistoryProvider
        + ModelStatsProvider
        + ModelFinder
        + ModelRecordRemover
        + SnapshotRecordRemover
        + Send
        + Sync
        + 'static,
    MConfig: ModelTrainingConfigProvider + Send + Sync + 'static,
    // データセットのアップロード(UploadDataset)用
    DG: DatasetIdGenerator + Send + Sync + 'static,
    DS: DatasetSaver + DatasetLayoutChecker + Send + Sync + 'static,
    DR: DatasetRegister + Send + Sync + 'static,
    // データセット一覧(ReadDatasetsSummary)と、学習開始時のデータセットの検索(StartTraining)で共有する
    DRD: DatasetReader + DatasetFinder + Send + Sync + 'static,
    // モデルの削除で、重みファイルの削除を C++ に頼む(RemoveModel)。スナップショットの削除(RemoveSnapshots)も
    WR: WeightFileRemover + SnapshotFileRemover + Send + Sync + 'static,
    // 最適化軌跡と損失ランドスケープの計算を C++ に頼む(AnalyzeWeights)
    WA: WeightAnalyzer + Send + Sync + 'static,
{
    Router::new().nest(
        "/api/v1",
        Router::new()
            .route("/capabilities", get(get_capabilities::<C>))
            .route("/trainings", post(start_training::<S, R, G, K, DRD>)) // 学習開始
            // 整合性チェックも、グラフの検証(S)とデータセットの検索(DRD)を学習開始と共有する
            .route("/trainings/validate", post(validate_training::<V, S, DRD>))
            .route("/trainings/{job_id}", get(get_training_process::<P>))
            .route(
                "/trainings/{job_id}/progress",
                get(stream_training_process::<P>),
            )
            .route("/trainings/{job_id}/stop", post(stop_training::<T>))
            .route("/trainings/{job_id}/status", get(get_training_status::<P>))
            // 学習済みモデル(学習再開の画面用)
            // TODO: API名を/modelsから/models/listに変更する。
            .route("/models", get(get_model_lists::<MSummary>))
            .route(
                "/models/{model_id}/config",
                get(get_model_config::<MConfig>),
            )
            .route(
                "/models/{model_id}/resume",
                post(resume_training::<MConfig, S, R, K>),
            )
            // 学習の記録(loss・学習率のグラフとメトリクスの表。フロントが SVG・CSV にする)
            .route(
                "/models/{model_id}/history",
                get(get_model_history::<MSummary>),
            )
            // 層ごとの学習の状態と、重みのスナップショット
            // (docs/issues/2026-12-16/層ごとの勾配ノルムと重みのノルムの記録.md)
            .route(
                "/models/{model_id}/layer-stats",
                get(get_layer_stats::<MSummary>),
            )
            .route(
                "/models/{model_id}/parameter-stats",
                get(get_parameter_stats::<MSummary>),
            )
            .route(
                "/models/{model_id}/channel-vectors",
                get(get_channel_vectors::<MSummary>),
            )
            .route(
                "/models/{model_id}/snapshots",
                get(get_snapshots::<MSummary>).delete(remove_snapshots::<MSummary, WR>),
            )
            // モデルの削除(重みファイルと、DB の学習履歴・model の行)
            .route(
                "/models/{model_id}/weight-trajectory",
                get(get_weight_trajectory::<MConfig, WA>),
            )
            .route(
                "/models/{model_id}/loss-landscape",
                post(compute_loss_landscape::<MConfig, WA>),
            )
            .route("/models/{model_id}", delete(remove_model::<MSummary, WR>))
            // データセット呼び出しAPI
            .route("/datasets", get(read_summary_datasets::<DRD>))
            // データセットのクラス名(損失のクラスごとの値の入力欄に使う)。クラスは C++ が数える(S)
            .route(
                "/datasets/{dataset_id}/classes",
                get(read_dataset_classes::<DRD, S>),
            )
            // データセット登録用API
            .route(
                "/datasets/upload",
                post(upload_dataset::<DG, DS, DR>)
                    .layer(DefaultBodyLimit::max(config.max_dataset_upload_bytes())),
            )
            .with_state(state),
    )
}
