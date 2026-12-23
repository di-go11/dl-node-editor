use thiserror::Error;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DatasetError {
    // データセットのメタデータ登録に失敗した場合のエラー
    #[error("Failed to register dataset metadata: {0}")]
    RegisterFailed(String),
    // データセットの保存に失敗した場合のエラー
    #[error("Failed to save dataset: {0}")]
    SaveFailed(String),
    // データセットの呼び出しに失敗した場合のエラー
    #[error("Failed to call dataset: {0}")]
    CallFailed(String),
    // データセットの読み込みに失敗した場合のエラー
    #[error("Failed to read dataset: {0}")]
    ReadFailed(String),
    // アップロード時に指定された形式を知らない(クライアントの誤り)
    #[error("Unknown dataset format: {0}")]
    UnknownFormat(String),
    // 解凍した中身が、指定された形式に必要なファイル構成になっていない(クライアントの誤り)。
    // missing は足りないファイル・ディレクトリ(RequiredEntry::display_name の表記)
    #[error("Dataset does not match the {format} layout; missing: {}", missing.join(", "))]
    LayoutMismatch {
        format: String,
        missing: Vec<String>,
    },
}

// データセットのクラスの一覧を学習エンジン(C++)に聞いたときのエラー(DatasetClassLister)
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum DatasetClassListError {
    // C++ と通信できない
    #[error("failed to call dataset class listing: {0}")]
    CallFailed(String),
    // データセットの色表(labelmap.txt)が読めない。設定ではなくデータセットの問題
    #[error("dataset is not readable: {0}")]
    DatasetUnreadable(String),
    // C++ が依頼を拒否した(Rust の検証漏れ)、または C++ の内部の失敗
    #[error("dataset class listing was rejected: {0}")]
    Rejected(String),
}

// GET /datasets/{dataset_id}/classes のエラー
#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum ReadDatasetClassesError {
    #[error("dataset not found: {0}")]
    DatasetNotFound(String),
    // DB からデータセットを引けなかった
    #[error("failed to read dataset: {0}")]
    DatasetReadFailed(String),
    #[error(transparent)]
    ListFailed(#[from] DatasetClassListError),
}
