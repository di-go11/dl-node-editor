use crate::training::SqliteTrainingRepository;
use entities::model::ModelId;
use usecases::model::{error::RemoveModelError, ports::ModelRecordRemover};

// 子のテーブルから順に消す(外部キー制約があるため。sqlx は SQLite の foreign_keys を既定で ON にする)。
// メトリクスと training_epochs・training_config は model_id を持たないので、training_runs から job_id をたどる。
// どの文も ? は 1 つ(model_id)だけ
const DELETE_STATEMENTS: [&str; 12] = [
    // 層ごとの学習の状態(0008)。training_epochs を参照するので先に消す
    "DELETE FROM layer_epoch_stats WHERE job_id IN (SELECT job_id FROM training_runs WHERE model_id = ?)",
    "DELETE FROM parameter_epoch_stats WHERE job_id IN (SELECT job_id FROM training_runs WHERE model_id = ?)",
    "DELETE FROM channel_epoch_vectors WHERE job_id IN (SELECT job_id FROM training_runs WHERE model_id = ?)",
    // 重みのスナップショットの記録(0008)。model を参照する
    "DELETE FROM weight_snapshots WHERE model_id = ?",
    "DELETE FROM segmentation_class_metrics WHERE job_id IN (SELECT job_id FROM training_runs WHERE model_id = ?)",
    "DELETE FROM classification_class_metrics WHERE job_id IN (SELECT job_id FROM training_runs WHERE model_id = ?)",
    "DELETE FROM segmentation_epoch_metrics WHERE job_id IN (SELECT job_id FROM training_runs WHERE model_id = ?)",
    "DELETE FROM classification_epoch_metrics WHERE job_id IN (SELECT job_id FROM training_runs WHERE model_id = ?)",
    "DELETE FROM training_epochs WHERE job_id IN (SELECT job_id FROM training_runs WHERE model_id = ?)",
    "DELETE FROM training_config WHERE job_id IN (SELECT job_id FROM training_runs WHERE model_id = ?)",
    "DELETE FROM training_runs WHERE model_id = ?",
    "DELETE FROM model WHERE model_id = ?",
];

impl ModelRecordRemover for SqliteTrainingRepository {
    // モデルの行がなくても成功にする(重みだけ消えて DB の削除に失敗した後の、やり直しのため)
    async fn remove_records(&self, model_id: &ModelId) -> Result<(), RemoveModelError> {
        let failed = |e: sqlx::Error| RemoveModelError::RecordRemoveFailed(e.to_string());

        // 1 トランザクションで消す。途中で失敗したら、どの行も消えない
        let mut tx = self.pool.begin().await.map_err(failed)?;
        for statement in DELETE_STATEMENTS {
            sqlx::query(statement)
                .bind(model_id.as_str())
                .execute(&mut *tx)
                .await
                .map_err(failed)?;
        }
        tx.commit().await.map_err(failed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sqlx::sqlite::SqlitePoolOptions;

    // 学習の記録が入るテーブル(model を除く)。消えたか・残ったかを数えるのに使う
    const TABLES: [&str; 11] = [
        "training_runs",
        "training_config",
        "training_epochs",
        "segmentation_epoch_metrics",
        "segmentation_class_metrics",
        "classification_epoch_metrics",
        "classification_class_metrics",
        "layer_epoch_stats",
        "parameter_epoch_stats",
        "channel_epoch_vectors",
        "weight_snapshots",
    ];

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

    async fn exec(repo: &SqliteTrainingRepository, sql: &str, job_id: &str) {
        sqlx::query(sql)
            .bind(job_id)
            .execute(&repo.pool)
            .await
            .unwrap();
    }

    // model の行と、run 1 つ分の記録(設定・エポック 1 つ・全メトリクス)を入れる
    async fn insert_model_with_run(repo: &SqliteTrainingRepository, model_id: &str, job_id: &str) {
        sqlx::query(
            "INSERT INTO model (model_id, model_name, created_at) VALUES (?, ?, '2026-12-10')",
        )
        .bind(model_id)
        .bind(format!("name-{model_id}"))
        .execute(&repo.pool)
        .await
        .unwrap();
        sqlx::query(
            "INSERT INTO training_runs (job_id, model_id, status, started_at) VALUES (?, ?, 'completed', '2026-12-10')",
        )
        .bind(job_id)
        .bind(model_id)
        .execute(&repo.pool)
        .await
        .unwrap();
        exec(
            repo,
            "INSERT INTO training_config (job_id, epochs, batch, device, dataset_path, save_last_every, \
             optimizer_type, learning_rate, weight_decay, loss_type, data_type, input_width, input_height, \
             task_type, annotation_type) \
             VALUES (?, 1, 1, 'cpu', '/datasets/x', 1, 'adam', 0.001, 0.0, 'cross_entropy', 'image', 32, 32, \
             'segmentation', 'pascal_voc')",
            job_id,
        )
        .await;
        exec(
            repo,
            "INSERT INTO training_epochs (job_id, epoch, epoch_elapsed_ms) VALUES (?, 0, 0)",
            job_id,
        )
        .await;
        exec(
            repo,
            "INSERT INTO segmentation_epoch_metrics (job_id, epoch) VALUES (?, 0)",
            job_id,
        )
        .await;
        exec(
            repo,
            "INSERT INTO segmentation_class_metrics (job_id, epoch, class_index) VALUES (?, 0, 0)",
            job_id,
        )
        .await;
        exec(
            repo,
            "INSERT INTO classification_epoch_metrics (job_id, epoch) VALUES (?, 0)",
            job_id,
        )
        .await;
        exec(repo, "INSERT INTO classification_class_metrics (job_id, epoch, class_index) VALUES (?, 0, 0)", job_id).await;
        exec(repo, "INSERT INTO layer_epoch_stats (job_id, epoch, node_id, nonfinite_batches) VALUES (?, 0, 'conv', 0)", job_id).await;
        exec(
            repo,
            "INSERT INTO parameter_epoch_stats (job_id, epoch, node_id, name, is_buffer, shape, numel, histogram) \
             VALUES (?, 0, 'conv', 'weight', 0, '[1]', 1, '[]')",
            job_id,
        )
        .await;
        exec(
            repo,
            "INSERT INTO channel_epoch_vectors (job_id, epoch, node_id, name, is_buffer, reduction, vector) \
             VALUES (?, 0, 'conv', 'weight', 0, 'out_norm', x'0000803f')",
            job_id,
        )
        .await;
        sqlx::query(
            "INSERT INTO weight_snapshots (model_id, epoch, job_id, is_init, is_fixed, is_best, precision, bytes, created_at) \
             VALUES (?, 0, ?, 1, 0, 0, 'fp32', 10, '2026-12-10')",
        )
        .bind(model_id)
        .bind(job_id)
        .execute(&repo.pool)
        .await
        .unwrap();
    }

    // そのモデル(と、その run)に関わる行の数を、テーブルごとに返す
    async fn count_rows(repo: &SqliteTrainingRepository, model_id: &str) -> Vec<(String, i64)> {
        let mut counts = Vec::new();
        let (models,): (i64,) = sqlx::query_as("SELECT COUNT(*) FROM model WHERE model_id = ?")
            .bind(model_id)
            .fetch_one(&repo.pool)
            .await
            .unwrap();
        counts.push(("model".to_string(), models));
        for table in TABLES {
            let sql = format!(
                "SELECT COUNT(*) FROM {table} WHERE job_id IN (SELECT job_id FROM training_runs WHERE model_id = ?)"
            );
            let (count,): (i64,) = sqlx::query_as(&sql)
                .bind(model_id)
                .fetch_one(&repo.pool)
                .await
                .unwrap();
            counts.push((table.to_string(), count));
        }
        counts
    }

    #[tokio::test]
    async fn removes_all_records_of_the_model() {
        let repo = gen_repository().await;
        insert_model_with_run(&repo, "model-1", "job-1").await;
        insert_model_with_run(&repo, "model-1-again", "job-2").await;
        // 同じモデルの 2 つ目の run(学習再開)
        sqlx::query(
            "INSERT INTO training_runs (job_id, model_id, status, started_at) VALUES ('job-3', 'model-1', 'stopped', '2026-12-11')",
        )
        .execute(&repo.pool)
        .await
        .unwrap();
        exec(
            &repo,
            "INSERT INTO training_epochs (job_id, epoch, epoch_elapsed_ms) VALUES (?, 0, 0)",
            "job-3",
        )
        .await;

        repo.remove_records(&ModelId::new("model-1").unwrap())
            .await
            .unwrap();

        // run の行が消えると job_id をたどれなくなるので、残っていないことは run の数とあわせて確かめる
        let (runs,): (i64,) =
            sqlx::query_as("SELECT COUNT(*) FROM training_runs WHERE job_id IN ('job-1', 'job-3')")
                .fetch_one(&repo.pool)
                .await
                .unwrap();
        assert_eq!(runs, 0);
        for table in TABLES.iter().skip(1) {
            let sql = format!("SELECT COUNT(*) FROM {table} WHERE job_id IN ('job-1', 'job-3')");
            let (count,): (i64,) = sqlx::query_as(&sql).fetch_one(&repo.pool).await.unwrap();
            assert_eq!(count, 0, "{table} に行が残っている");
        }
        assert!(count_rows(&repo, "model-1")
            .await
            .iter()
            .all(|(_, n)| *n == 0));
    }

    #[tokio::test]
    async fn keeps_records_of_other_models() {
        let repo = gen_repository().await;
        insert_model_with_run(&repo, "model-1", "job-1").await;
        insert_model_with_run(&repo, "model-2", "job-2").await;

        repo.remove_records(&ModelId::new("model-1").unwrap())
            .await
            .unwrap();

        for (table, count) in count_rows(&repo, "model-2").await {
            assert_eq!(count, 1, "model-2 の {table} が消えている");
        }
    }

    #[tokio::test]
    async fn succeeds_when_model_does_not_exist() {
        let repo = gen_repository().await;

        let result = repo.remove_records(&ModelId::new("model-1").unwrap()).await;

        assert_eq!(result, Ok(()));
    }
}
