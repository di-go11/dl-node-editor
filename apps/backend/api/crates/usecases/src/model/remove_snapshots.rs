use super::{
    error::RemoveModelError,
    ports::{ModelFinder, SnapshotFileRemover, SnapshotRecordRemover},
};
use entities::model::ModelId;

// モデルの重みのスナップショット(ファイルと weight_snapshots の行)を消す。
// best / last の重みと、層ごとの学習の記録((A)〜(C))は残す
pub struct RemoveSnapshots<R, W, M> {
    finder: R,
    file_remover: W,
    record_remover: M,
}

impl<R, W, M> RemoveSnapshots<R, W, M>
where
    R: ModelFinder,
    W: SnapshotFileRemover,
    M: SnapshotRecordRemover,
{
    pub fn new(finder: R, file_remover: W, record_remover: M) -> Self {
        Self {
            finder,
            file_remover,
            record_remover,
        }
    }

    pub async fn execute(&self, model_id: &ModelId) -> Result<(), RemoveModelError> {
        let Some(model_id) = self.finder.find(model_id).await? else {
            return Err(RemoveModelError::NotFound(model_id.as_str().to_string()));
        };
        // RemoveModel と同じく、ファイルを先に消す(先に行を消してファイルの削除に失敗すると、一覧に出ないファイルが残る)
        self.file_remover.remove_snapshot_files(&model_id).await?;
        self.record_remover.remove_snapshot_records(&model_id).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    #[derive(Default)]
    struct Calls(Mutex<Vec<String>>);
    impl Calls {
        fn push(&self, call: &str) {
            self.0.lock().unwrap().push(call.to_string());
        }
        fn get(&self) -> Vec<String> {
            self.0.lock().unwrap().clone()
        }
    }

    struct FakeFinder(bool);
    impl ModelFinder for FakeFinder {
        async fn find(&self, model_id: &ModelId) -> Result<Option<ModelId>, RemoveModelError> {
            Ok(self.0.then(|| model_id.clone()))
        }
    }

    struct FakeFileRemover<'a> {
        calls: &'a Calls,
        fail: bool,
    }
    impl SnapshotFileRemover for FakeFileRemover<'_> {
        async fn remove_snapshot_files(&self, model_id: &ModelId) -> Result<(), RemoveModelError> {
            self.calls.push(&format!("files:{}", model_id.as_str()));
            if self.fail {
                return Err(RemoveModelError::WeightRemoveFailed("error".to_string()));
            }
            Ok(())
        }
    }

    struct FakeRecordRemover<'a> {
        calls: &'a Calls,
    }
    impl SnapshotRecordRemover for FakeRecordRemover<'_> {
        async fn remove_snapshot_records(
            &self,
            model_id: &ModelId,
        ) -> Result<(), RemoveModelError> {
            self.calls.push(&format!("records:{}", model_id.as_str()));
            Ok(())
        }
    }

    async fn run(found: bool, fail: bool, calls: &Calls) -> Result<(), RemoveModelError> {
        RemoveSnapshots::new(
            FakeFinder(found),
            FakeFileRemover { calls, fail },
            FakeRecordRemover { calls },
        )
        .execute(&ModelId::new("id-1").unwrap())
        .await
    }

    #[tokio::test]
    async fn removes_files_before_records() {
        let calls = Calls::default();
        assert_eq!(run(true, false, &calls).await, Ok(()));
        assert_eq!(calls.get(), vec!["files:id-1", "records:id-1"]);
    }

    #[tokio::test]
    async fn unknown_model_is_not_found() {
        let calls = Calls::default();
        assert_eq!(
            run(false, false, &calls).await,
            Err(RemoveModelError::NotFound("id-1".to_string()))
        );
        assert!(calls.get().is_empty());
    }

    #[tokio::test]
    async fn records_are_kept_when_file_removal_fails() {
        let calls = Calls::default();
        assert!(run(true, true, &calls).await.is_err());
        assert_eq!(calls.get(), vec!["files:id-1"]);
    }
}
