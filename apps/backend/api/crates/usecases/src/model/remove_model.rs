use super::{
    error::RemoveModelError,
    ports::{ModelFinder, ModelRecordRemover, WeightFileRemover},
};
use entities::model::ModelId;

// モデルを削除する(重みファイルと、DB の学習履歴・model の行)。
// 学習中かの判定は GUI で行う(docs/issues/2026-12-09/重みファイルとデータセットの削除.md)。
pub struct RemoveModel<R, W, M> {
    finder: R,
    weight_remover: W,
    record_remover: M,
}

impl<R, W, M> RemoveModel<R, W, M>
where
    R: ModelFinder,
    W: WeightFileRemover,
    M: ModelRecordRemover,
{
    pub fn new(finder: R, weight_remover: W, record_remover: M) -> Self {
        Self {
            finder,
            weight_remover,
            record_remover,
        }
    }

    pub async fn execute(&self, model_id: &ModelId) -> Result<(), RemoveModelError> {
        let Some(model_id) = self.finder.find(model_id).await? else {
            return Err(RemoveModelError::NotFound(model_id.as_str().to_string()));
        };
        // 重みを先に消す。先に DB を消して重みの削除に失敗すると、どこからも見えない重みファイルが残る。
        // 重みの削除は冪等なので、DB の削除で失敗しても、もう一度実行すれば最後まで消える
        self.weight_remover.remove_weight_files(&model_id).await?;
        self.record_remover.remove_records(&model_id).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::sync::Mutex;

    // 呼ばれた順を記録する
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

    struct FakeReader(Option<&'static str>);
    impl ModelFinder for FakeReader {
        async fn find(&self, _: &ModelId) -> Result<Option<ModelId>, RemoveModelError> {
            Ok(self.0.map(|id| ModelId::new(id).unwrap()))
        }
    }

    struct FakeWeightRemover<'a> {
        calls: &'a Calls,
        fail: bool,
    }
    impl WeightFileRemover for FakeWeightRemover<'_> {
        async fn remove_weight_files(&self, model_id: &ModelId) -> Result<(), RemoveModelError> {
            self.calls.push(&format!("weight:{}", model_id.as_str()));
            if self.fail {
                return Err(RemoveModelError::WeightRemoveFailed("error".to_string()));
            }
            Ok(())
        }
    }

    struct FakeRecordRemover<'a> {
        calls: &'a Calls,
    }
    impl ModelRecordRemover for FakeRecordRemover<'_> {
        async fn remove_records(&self, model_id: &ModelId) -> Result<(), RemoveModelError> {
            self.calls.push(&format!("record:{}", model_id.as_str()));
            Ok(())
        }
    }

    fn usecase<'a>(
        found: Option<&'static str>,
        weight_fails: bool,
        calls: &'a Calls,
    ) -> RemoveModel<FakeReader, FakeWeightRemover<'a>, FakeRecordRemover<'a>> {
        RemoveModel::new(
            FakeReader(found),
            FakeWeightRemover {
                calls,
                fail: weight_fails,
            },
            FakeRecordRemover { calls },
        )
    }

    #[tokio::test]
    async fn removes_weight_files_before_records() {
        let calls = Calls::default();
        let result = usecase(Some("id-1"), false, &calls)
            .execute(&ModelId::new("id-1").unwrap())
            .await;
        assert_eq!(result, Ok(()));
        assert_eq!(calls.get(), vec!["weight:id-1", "record:id-1"]);
    }

    #[tokio::test]
    async fn unknown_model_is_not_found_and_removes_nothing() {
        let calls = Calls::default();
        let result = usecase(None, false, &calls)
            .execute(&ModelId::new("id-1").unwrap())
            .await;
        assert_eq!(result, Err(RemoveModelError::NotFound("id-1".to_string())));
        assert!(calls.get().is_empty());
    }

    #[tokio::test]
    async fn records_are_kept_when_weight_removal_fails() {
        let calls = Calls::default();
        let result = usecase(Some("id-1"), true, &calls)
            .execute(&ModelId::new("id-1").unwrap())
            .await;
        assert!(matches!(
            result,
            Err(RemoveModelError::WeightRemoveFailed(_))
        ));
        assert_eq!(calls.get(), vec!["weight:id-1"]);
    }
}
