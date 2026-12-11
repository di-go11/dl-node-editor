use crate::training::SqliteTrainingRepository;
use entities::model::ModelId;
use sqlx::Row;
use usecases::model::{error::RemoveModelError, ports::ModelFinder};

impl ModelFinder for SqliteTrainingRepository {
    async fn find(&self, model_id: &ModelId) -> Result<Option<ModelId>, RemoveModelError> {
        let row = sqlx::query("SELECT model_id FROM model WHERE model_id = ?")
            .bind(model_id.as_str())
            .fetch_optional(&self.pool)
            .await
            .map_err(|e| RemoveModelError::ReadFailed(e.to_string()))?;

        // 見つからないのは異常ではないので None を返す(RemoveModel が NotFound にする)
        let Some(row) = row else {
            return Ok(None);
        };
        let id: String = row.get("model_id");
        ModelId::new(id)
            .map(Some)
            .map_err(|e| RemoveModelError::ReadFailed(e.to_string()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sqlx::sqlite::SqlitePoolOptions;

    // インメモリ DB は接続ごとに別物になるため、接続を 1 本に絞る
    async fn gen_repository() -> SqliteTrainingRepository {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        sqlx::migrate!("./src/migrations").run(&pool).await.unwrap();
        SqliteTrainingRepository::new(pool)
    }

    #[tokio::test]
    async fn finds_existing_model() {
        let repo = gen_repository().await;
        sqlx::query("INSERT INTO model (model_id, model_name, created_at) VALUES ('model-1', 'a', '2026-12-10')")
            .execute(&repo.pool)
            .await
            .unwrap();

        let found = repo.find(&ModelId::new("model-1").unwrap()).await.unwrap();

        assert_eq!(found, Some(ModelId::new("model-1").unwrap()));
    }

    #[tokio::test]
    async fn returns_none_for_unknown_model() {
        let repo = gen_repository().await;

        let found = repo.find(&ModelId::new("model-1").unwrap()).await.unwrap();

        assert_eq!(found, None);
    }
}
