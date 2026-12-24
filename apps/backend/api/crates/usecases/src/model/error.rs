use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ModelRepositoryError {
    // FetchError
    #[error(transparent)]
    Fetch(#[from] FetchModelError),
}
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum FetchModelError {
    // クエリの実行に失敗した(DB に接続できないなど)
    #[error("invalid fetch query: {0}")]
    InvalidQuery(String),
    #[error("model not found: {0}")]
    NotFound(String),
    // DB の値を entity に戻せない(未知の optimizer_type、壊れた JSON など)
    #[error("stored model data is invalid: {0}")]
    InvalidData(String),
    // model.model_graph が NULL(0002 より前に作られたモデル)。再開できない
    #[error("model graph is not saved: {0}")]
    GraphNotSaved(String),
}

// モデルの削除(RemoveModel)のエラー
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum RemoveModelError {
    // 指定のモデルが DB にない(404)
    #[error("model not found: {0}")]
    NotFound(String),
    // DB の読み出しに失敗した(500)
    #[error("failed to read model: {0}")]
    ReadFailed(String),
    // C++ が重みファイルを消せなかった(RemoveCheckpointResponse.success = false。500)
    #[error("failed to remove weight files: {0}")]
    WeightRemoveFailed(String),
    // 学習エンジン(C++)に届かない(502)
    #[error("training engine is unavailable: {0}")]
    EngineUnavailable(String),
    // DB の行の削除に失敗した(500)
    #[error("failed to remove model records: {0}")]
    RecordRemoveFailed(String),
}

// 重みの解析(軌跡・損失ランドスケープ)のエラー
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WeightAnalysisError {
    // モデルの学習設定を読めない(NotFound は 404、それ以外は 500 か 409)
    #[error(transparent)]
    Fetch(#[from] FetchModelError),
    // 学習中、またはほかの解析を実行中(409)
    #[error("training engine is busy: {0}")]
    Busy(String),
    // スナップショットがない・指定のエポックやノードがない など(409)
    #[error("cannot analyze: {0}")]
    Precondition(String),
    // 依頼の中身が受け付けられない(400)
    #[error("invalid analysis request: {0}")]
    InvalidRequest(String),
    // 学習エンジン(C++)に届かない(502)
    #[error("training engine is unavailable: {0}")]
    EngineUnavailable(String),
    // 計算に失敗した(500)
    #[error("weight analysis failed: {0}")]
    Failed(String),
}
