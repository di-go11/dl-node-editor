use entities::dataset::DatasetId;
use entities::training::config::ImageAnnotationConfig;

use super::error::ReadDatasetClassesError;
use super::ports::{DatasetClassLister, DatasetFinder};

// 登録済みデータセットのクラス名を、クラス ID の順に返す(GET /datasets/{dataset_id}/classes)。
// 学習設定の画面が、損失のクラスごとの値(重み・除外・α)の入力欄にクラス名を出すために使う。
// クラスの決め方は形式(annotation)で変わるので、学習設定で選んだ形式を受け取る。
pub struct ReadDatasetClasses<F, L> {
    datasets: F,
    lister: L,
}

impl<F: DatasetFinder, L: DatasetClassLister> ReadDatasetClasses<F, L> {
    pub fn new(datasets: F, lister: L) -> Self {
        Self { datasets, lister }
    }

    pub async fn execute(
        &self,
        dataset_id: &DatasetId,
        annotation: &ImageAnnotationConfig,
    ) -> Result<Vec<String>, ReadDatasetClassesError> {
        let dataset = self
            .datasets
            .find(dataset_id)
            .await
            .map_err(|e| ReadDatasetClassesError::DatasetReadFailed(e.to_string()))?
            .ok_or_else(|| {
                ReadDatasetClassesError::DatasetNotFound(dataset_id.as_str().to_string())
            })?;
        Ok(self
            .lister
            .list_classes(annotation, &dataset.dataset_path)
            .await?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::error::{DatasetClassListError, DatasetError};
    use entities::dataset::DatasetConfig;
    use std::sync::Mutex;

    struct FakeFinder(Option<DatasetConfig>);
    impl DatasetFinder for FakeFinder {
        async fn find(&self, _: &DatasetId) -> Result<Option<DatasetConfig>, DatasetError> {
            Ok(self.0.clone())
        }
    }

    struct FakeLister {
        result: Result<Vec<String>, DatasetClassListError>,
        called_with: Mutex<Option<(ImageAnnotationConfig, String)>>,
    }
    impl DatasetClassLister for FakeLister {
        async fn list_classes(
            &self,
            annotation: &ImageAnnotationConfig,
            dataset_path: &str,
        ) -> Result<Vec<String>, DatasetClassListError> {
            *self.called_with.lock().unwrap() =
                Some((annotation.clone(), dataset_path.to_string()));
            self.result.clone()
        }
    }

    fn dataset() -> DatasetConfig {
        DatasetConfig {
            dataset_id: DatasetId::new("d1").unwrap(),
            dataset_name: "broccoli".to_string(),
            dataset_type: "original".to_string(),
            dataset_path: "/datasets/d1".to_string(),
            created_at: "2026-12-23T00:00:00Z".to_string(),
            updated_at: None,
        }
    }

    fn lister(result: Result<Vec<String>, DatasetClassListError>) -> FakeLister {
        FakeLister {
            result,
            called_with: Mutex::new(None),
        }
    }

    #[tokio::test]
    async fn returns_class_names_for_the_dataset_path_and_annotation() {
        let usecase = ReadDatasetClasses::new(
            FakeFinder(Some(dataset())),
            lister(Ok(vec!["background".to_string(), "bloccolli".to_string()])),
        );
        let classes = usecase
            .execute(
                &DatasetId::new("d1").unwrap(),
                &ImageAnnotationConfig::Original,
            )
            .await
            .unwrap();
        assert_eq!(classes, vec!["background", "bloccolli"]);
        assert_eq!(
            *usecase.lister.called_with.lock().unwrap(),
            Some((ImageAnnotationConfig::Original, "/datasets/d1".to_string()))
        );
    }

    #[tokio::test]
    async fn unknown_dataset_is_not_found() {
        let usecase = ReadDatasetClasses::new(FakeFinder(None), lister(Ok(vec![])));
        let result = usecase
            .execute(
                &DatasetId::new("nope").unwrap(),
                &ImageAnnotationConfig::Original,
            )
            .await;
        assert_eq!(
            result,
            Err(ReadDatasetClassesError::DatasetNotFound("nope".to_string()))
        );
    }

    #[tokio::test]
    async fn passes_through_unreadable_dataset() {
        let usecase = ReadDatasetClasses::new(
            FakeFinder(Some(dataset())),
            lister(Err(DatasetClassListError::DatasetUnreadable(
                "labelmap".to_string(),
            ))),
        );
        let result = usecase
            .execute(
                &DatasetId::new("d1").unwrap(),
                &ImageAnnotationConfig::Original,
            )
            .await;
        assert_eq!(
            result,
            Err(ReadDatasetClassesError::ListFailed(
                DatasetClassListError::DatasetUnreadable("labelmap".to_string())
            ))
        );
    }
}
