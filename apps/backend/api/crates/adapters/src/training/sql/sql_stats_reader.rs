// 層ごとの学習の状態((A)〜(C))とスナップショットの一覧((D))を DB から読み出す処理。
// docs/issues/2026-12-16/層ごとの勾配ノルムと重みのノルムの記録.md
use super::sql_model_reader::read_snapshot_precision;
use super::SqliteTrainingRepository;
use entities::model::{EpochValues, ModelId, WeightSnapshotList};
use entities::training::{
    ChannelReduction, ChannelVector, LayerEpochStats, ParameterEpochStats, WeightSnapshot,
};
use sqlx::sqlite::SqliteRow;
use sqlx::Row;
use std::collections::HashMap;
use usecases::model::error::{FetchModelError, RemoveModelError};
use usecases::model::ports::{ModelStatsProvider, SnapshotRecordRemover};

impl ModelStatsProvider for SqliteTrainingRepository {
    async fn fetch_layer_stats(
        &self,
        model_id: &ModelId,
    ) -> Result<Vec<EpochValues<LayerEpochStats>>, FetchModelError> {
        let rows = self
            .fetch_epoch_rows(
                model_id,
                "SELECT s.job_id, s.epoch, s.node_id, s.grad_norm_mean, s.grad_norm_max, s.weight_norm, \
                        s.update_ratio, s.nonfinite_batches, s.distance_from_init, s.cosine_to_init, \
                        s.distance_from_previous \
                 FROM layer_epoch_stats s JOIN training_runs r ON r.job_id = s.job_id \
                 WHERE r.model_id = ? ORDER BY s.epoch, s.rowid",
                None,
            )
            .await?;
        group_by_epoch(rows, |row| {
            Ok(LayerEpochStats {
                node_id: get(row, "node_id")?,
                grad_norm_mean: get(row, "grad_norm_mean")?,
                grad_norm_max: get(row, "grad_norm_max")?,
                weight_norm: get(row, "weight_norm")?,
                update_ratio: get(row, "update_ratio")?,
                nonfinite_batches: get(row, "nonfinite_batches")?,
                distance_from_init: get(row, "distance_from_init")?,
                cosine_to_init: get(row, "cosine_to_init")?,
                distance_from_previous: get(row, "distance_from_previous")?,
            })
        })
    }

    async fn fetch_parameter_stats(
        &self,
        model_id: &ModelId,
        node_id: Option<&str>,
    ) -> Result<Vec<EpochValues<ParameterEpochStats>>, FetchModelError> {
        let rows = self
            .fetch_epoch_rows(
                model_id,
                "SELECT s.job_id, s.epoch, s.node_id, s.name, s.is_buffer, s.shape, s.numel, s.l2_norm, \
                        s.mean, s.std, s.min, s.max, s.near_zero_ratio, s.histogram \
                 FROM parameter_epoch_stats s JOIN training_runs r ON r.job_id = s.job_id \
                 WHERE r.model_id = ? AND (? IS NULL OR s.node_id = ?) ORDER BY s.epoch, s.rowid",
                Some(node_id),
            )
            .await?;
        group_by_epoch(rows, |row| {
            let numel: i64 = get(row, "numel")?;
            Ok(ParameterEpochStats {
                node_id: get(row, "node_id")?,
                name: get(row, "name")?,
                is_buffer: get(row, "is_buffer")?,
                shape: serde_json::from_str(&get::<String>(row, "shape")?).map_err(invalid)?,
                numel: u64::try_from(numel).map_err(invalid)?,
                l2_norm: get(row, "l2_norm")?,
                mean: get(row, "mean")?,
                std: get(row, "std")?,
                min: get(row, "min")?,
                max: get(row, "max")?,
                near_zero_ratio: get(row, "near_zero_ratio")?,
                histogram: serde_json::from_str(&get::<String>(row, "histogram")?)
                    .map_err(invalid)?,
            })
        })
    }

    async fn fetch_channel_vectors(
        &self,
        model_id: &ModelId,
        node_id: &str,
    ) -> Result<Vec<EpochValues<ChannelVector>>, FetchModelError> {
        let rows = self
            .fetch_epoch_rows(
                model_id,
                "SELECT s.job_id, s.epoch, s.node_id, s.name, s.is_buffer, s.reduction, s.vector \
                 FROM channel_epoch_vectors s JOIN training_runs r ON r.job_id = s.job_id \
                 WHERE r.model_id = ? AND (? IS NULL OR s.node_id = ?) ORDER BY s.epoch, s.rowid",
                Some(Some(node_id)),
            )
            .await?;
        group_by_epoch(rows, |row| {
            let reduction = match get::<String>(row, "reduction")?.as_str() {
                "values" => ChannelReduction::Values,
                "out_norm" => ChannelReduction::OutNorm,
                other => return Err(invalid(format!("unknown reduction: {other}"))),
            };
            Ok(ChannelVector {
                node_id: get(row, "node_id")?,
                name: get(row, "name")?,
                is_buffer: get(row, "is_buffer")?,
                reduction,
                values: decode_f32_le(&get::<Vec<u8>>(row, "vector")?)?,
            })
        })
    }

    async fn fetch_snapshots(
        &self,
        model_id: &ModelId,
    ) -> Result<WeightSnapshotList, FetchModelError> {
        self.require_model(model_id).await?;
        let rows = sqlx::query(
            "SELECT epoch, is_init, is_fixed, is_best, precision, bytes \
             FROM weight_snapshots WHERE model_id = ? ORDER BY epoch",
        )
        .bind(model_id.as_str())
        .fetch_all(&self.pool)
        .await
        .map_err(query_failed)?;
        let snapshots = rows
            .iter()
            .map(|row| {
                let bytes: i64 = get(row, "bytes")?;
                Ok(WeightSnapshot {
                    epoch: get(row, "epoch")?,
                    is_init: get(row, "is_init")?,
                    is_fixed: get(row, "is_fixed")?,
                    is_best: get(row, "is_best")?,
                    precision: read_snapshot_precision(&get::<String>(row, "precision")?)?,
                    bytes: u64::try_from(bytes).map_err(invalid)?,
                })
            })
            .collect::<Result<Vec<_>, FetchModelError>>()?;
        let total_bytes = snapshots.iter().map(|s| s.bytes).sum();
        Ok(WeightSnapshotList {
            snapshots,
            total_bytes,
        })
    }
}

impl SnapshotRecordRemover for SqliteTrainingRepository {
    async fn remove_snapshot_records(&self, model_id: &ModelId) -> Result<(), RemoveModelError> {
        sqlx::query("DELETE FROM weight_snapshots WHERE model_id = ?")
            .bind(model_id.as_str())
            .execute(&self.pool)
            .await
            .map_err(|e| RemoveModelError::RecordRemoveFailed(e.to_string()))?;
        Ok(())
    }
}

impl SqliteTrainingRepository {
    async fn require_model(&self, model_id: &ModelId) -> Result<(), FetchModelError> {
        sqlx::query("SELECT 1 FROM model WHERE model_id = ?")
            .bind(model_id.as_str())
            .fetch_optional(&self.pool)
            .await
            .map_err(query_failed)?
            .map(|_| ())
            .ok_or_else(|| FetchModelError::NotFound(model_id.as_str().to_string()))
    }

    // エポックごとに、そのエポックを記録した最後の run(学習の記録と同じ順)の job_id
    async fn latest_job_per_epoch(
        &self,
        model_id: &ModelId,
    ) -> Result<HashMap<u32, String>, FetchModelError> {
        let rows = sqlx::query(
            "SELECT e.job_id, e.epoch FROM training_epochs e \
             JOIN training_runs r ON r.job_id = e.job_id \
             WHERE r.model_id = ? ORDER BY r.started_at, r.rowid, e.epoch",
        )
        .bind(model_id.as_str())
        .fetch_all(&self.pool)
        .await
        .map_err(query_failed)?;
        let mut latest = HashMap::new();
        for row in &rows {
            // 後の run が上書きする
            latest.insert(get::<u32>(row, "epoch")?, get::<String>(row, "job_id")?);
        }
        Ok(latest)
    }

    // query の行のうち、エポックごとに最後の run の行だけを返す。
    // query は model_id を 1 つ目に bind し、node_id があれば (? IS NULL OR s.node_id = ?) で 2 回 bind する
    async fn fetch_epoch_rows(
        &self,
        model_id: &ModelId,
        query: &str,
        node_id: Option<Option<&str>>,
    ) -> Result<Vec<SqliteRow>, FetchModelError> {
        self.require_model(model_id).await?;
        let latest = self.latest_job_per_epoch(model_id).await?;
        let mut q = sqlx::query(query).bind(model_id.as_str());
        if let Some(node_id) = node_id {
            q = q.bind(node_id).bind(node_id);
        }
        let rows = q.fetch_all(&self.pool).await.map_err(query_failed)?;
        let mut kept = Vec::with_capacity(rows.len());
        for row in rows {
            let epoch: u32 = get(&row, "epoch")?;
            let job_id: String = get(&row, "job_id")?;
            if latest.get(&epoch) == Some(&job_id) {
                kept.push(row);
            }
        }
        Ok(kept)
    }
}

// エポックの順に並んだ行を、エポックごとにまとめる
fn group_by_epoch<T>(
    rows: Vec<SqliteRow>,
    read: impl Fn(&SqliteRow) -> Result<T, FetchModelError>,
) -> Result<Vec<EpochValues<T>>, FetchModelError> {
    let mut grouped: Vec<EpochValues<T>> = Vec::new();
    for row in &rows {
        let epoch: u32 = get(row, "epoch")?;
        let value = read(row)?;
        match grouped.last_mut() {
            Some(last) if last.epoch == epoch => last.values.push(value),
            _ => grouped.push(EpochValues {
                epoch,
                values: vec![value],
            }),
        }
    }
    Ok(grouped)
}

// sql_recorder.rs の encode_f32_le の逆
pub(crate) fn decode_f32_le(bytes: &[u8]) -> Result<Vec<f32>, FetchModelError> {
    if bytes.len() % 4 != 0 {
        return Err(invalid(format!(
            "vector length is not a multiple of 4: {}",
            bytes.len()
        )));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect())
}

fn get<'r, T>(row: &'r SqliteRow, column: &str) -> Result<T, FetchModelError>
where
    T: sqlx::Decode<'r, sqlx::Sqlite> + sqlx::Type<sqlx::Sqlite>,
{
    row.try_get(column).map_err(invalid)
}

fn invalid(e: impl std::fmt::Display) -> FetchModelError {
    FetchModelError::InvalidData(e.to_string())
}

fn query_failed(e: sqlx::Error) -> FetchModelError {
    FetchModelError::InvalidQuery(e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::training::sql::sql_recorder::encode_f32_le;
    use sqlx::sqlite::SqlitePoolOptions;

    async fn gen_repository() -> SqliteTrainingRepository {
        let pool = SqlitePoolOptions::new()
            .max_connections(1)
            .connect("sqlite::memory:")
            .await
            .unwrap();
        sqlx::migrate!("./src/migrations").run(&pool).await.unwrap();
        SqliteTrainingRepository::new(pool)
    }

    async fn exec(repo: &SqliteTrainingRepository, sql: &str) {
        sqlx::query(sql).execute(&repo.pool).await.unwrap();
    }

    // model-1 に run が 2 つ(job-a がエポック 1, 2、再開した job-b がエポック 2, 3)。
    // 各エポックに node conv と bn の (A)(B)(C) を入れる。値は job ごとに変えて、どちらの run の行かを見分ける
    async fn seed(repo: &SqliteTrainingRepository) {
        exec(
            repo,
            "INSERT INTO model (model_id, model_name, created_at) VALUES ('model-1', 'm', '2026-01-01')",
        )
        .await;
        for (job, started) in [
            ("job-a", "2026-01-01T00:00:00"),
            ("job-b", "2026-01-02T00:00:00"),
        ] {
            exec(
                repo,
                &format!(
                    "INSERT INTO training_runs (job_id, model_id, status, started_at) \
                     VALUES ('{job}', 'model-1', 'COMPLETED', '{started}')"
                ),
            )
            .await;
        }
        for (job, epoch, value) in [
            ("job-a", 1, 1.0),
            ("job-a", 2, 2.0),
            ("job-b", 2, 20.0),
            ("job-b", 3, 30.0),
        ] {
            exec(
                repo,
                &format!(
                    "INSERT INTO training_epochs (job_id, epoch, train_loss, val_loss, epoch_elapsed_ms) \
                     VALUES ('{job}', {epoch}, 0.5, 0.5, 10)"
                ),
            )
            .await;
            for node in ["conv", "bn"] {
                exec(
                    repo,
                    &format!(
                        "INSERT INTO layer_epoch_stats (job_id, epoch, node_id, grad_norm_mean, weight_norm, nonfinite_batches) \
                         VALUES ('{job}', {epoch}, '{node}', NULL, {value}, 0)"
                    ),
                )
                .await;
                exec(
                    repo,
                    &format!(
                        "INSERT INTO parameter_epoch_stats (job_id, epoch, node_id, name, is_buffer, shape, numel, l2_norm, histogram) \
                         VALUES ('{job}', {epoch}, '{node}', 'weight', 0, '[2,3]', 6, {value}, '[1,0,5]')"
                    ),
                )
                .await;
                sqlx::query(
                    "INSERT INTO channel_epoch_vectors (job_id, epoch, node_id, name, is_buffer, reduction, vector) \
                     VALUES (?, ?, ?, 'weight', 0, 'out_norm', ?)",
                )
                .bind(job)
                .bind(epoch)
                .bind(node)
                .bind(encode_f32_le(&[value as f32, -1.5]))
                .execute(&repo.pool)
                .await
                .unwrap();
            }
        }
    }

    fn model() -> ModelId {
        ModelId::new("model-1").unwrap()
    }

    #[tokio::test]
    async fn layer_stats_use_the_latest_run_for_each_epoch() {
        let repo = gen_repository().await;
        seed(&repo).await;
        let stats = repo.fetch_layer_stats(&model()).await.unwrap();
        let epochs: Vec<u32> = stats.iter().map(|e| e.epoch).collect();
        assert_eq!(epochs, vec![1, 2, 3]);
        // エポック 2 は再開した job-b の値
        let weight_norms: Vec<Option<f64>> =
            stats.iter().map(|e| e.values[0].weight_norm).collect();
        assert_eq!(weight_norms, vec![Some(1.0), Some(20.0), Some(30.0)]);
        // 記録した順(層の並び順)のまま。NULL は None
        let nodes: Vec<&str> = stats[1].values.iter().map(|v| v.node_id.as_str()).collect();
        assert_eq!(nodes, vec!["conv", "bn"]);
        assert_eq!(stats[0].values[0].grad_norm_mean, None);
    }

    #[tokio::test]
    async fn parameter_stats_can_be_filtered_by_node() {
        let repo = gen_repository().await;
        seed(&repo).await;
        let all = repo.fetch_parameter_stats(&model(), None).await.unwrap();
        assert_eq!(all[0].values.len(), 2);
        let bn = repo
            .fetch_parameter_stats(&model(), Some("bn"))
            .await
            .unwrap();
        assert_eq!(bn.len(), 3);
        assert!(bn
            .iter()
            .all(|e| e.values.len() == 1 && e.values[0].node_id == "bn"));
        assert_eq!(bn[1].values[0].l2_norm, Some(20.0));
        assert_eq!(bn[1].values[0].shape, vec![2, 3]);
        assert_eq!(bn[1].values[0].histogram, vec![1, 0, 5]);
    }

    #[tokio::test]
    async fn channel_vectors_are_decoded_from_f32_le() {
        let repo = gen_repository().await;
        seed(&repo).await;
        let vectors = repo.fetch_channel_vectors(&model(), "conv").await.unwrap();
        assert_eq!(vectors.len(), 3);
        assert_eq!(vectors[2].values[0].values, vec![30.0, -1.5]);
        assert_eq!(vectors[2].values[0].reduction, ChannelReduction::OutNorm);
    }

    #[tokio::test]
    async fn unknown_model_is_not_found() {
        let repo = gen_repository().await;
        let missing = ModelId::new("missing").unwrap();
        assert!(matches!(
            repo.fetch_layer_stats(&missing).await,
            Err(FetchModelError::NotFound(_))
        ));
        assert!(matches!(
            repo.fetch_snapshots(&missing).await,
            Err(FetchModelError::NotFound(_))
        ));
    }

    #[tokio::test]
    async fn snapshots_are_listed_with_total_bytes_and_removed() {
        let repo = gen_repository().await;
        seed(&repo).await;
        exec(
            &repo,
            "INSERT INTO weight_snapshots (model_id, epoch, job_id, is_init, is_fixed, is_best, precision, bytes, created_at) VALUES \
             ('model-1', 2, 'job-a', 0, 1, 1, 'fp16', 100, 'x'), \
             ('model-1', 0, 'job-a', 1, 1, 0, 'fp32', 200, 'x')",
        )
        .await;
        let list = repo.fetch_snapshots(&model()).await.unwrap();
        assert_eq!(list.total_bytes, 300);
        let epochs: Vec<u32> = list.snapshots.iter().map(|s| s.epoch).collect();
        assert_eq!(epochs, vec![0, 2]);
        assert!(list.snapshots[0].is_init);

        repo.remove_snapshot_records(&model()).await.unwrap();
        let list = repo.fetch_snapshots(&model()).await.unwrap();
        assert!(list.snapshots.is_empty());
        // (A) の記録は残る
        assert_eq!(repo.fetch_layer_stats(&model()).await.unwrap().len(), 3);
    }

    // 進捗の記録(insert_epoch)で入れた値が、そのまま読み出せる
    #[tokio::test]
    async fn recorded_stats_and_snapshots_round_trip() {
        use entities::training::config::SnapshotPrecision;
        use entities::training::{ModelStats, TrainingJobStatus, TrainingProcess};
        use usecases::model::ports::ModelHistoryProvider;
        use usecases::training::TrainingProgressRecorder;

        let repo = gen_repository().await;
        exec(
            &repo,
            "INSERT INTO model (model_id, model_name, created_at) VALUES ('model-1', 'm', '2026-01-01')",
        )
        .await;
        exec(
            &repo,
            "INSERT INTO training_runs (job_id, model_id, status, started_at) \
             VALUES ('job-a', 'model-1', 'running', '2026-01-01T00:00:00')",
        )
        .await;
        let layer = LayerEpochStats {
            node_id: "conv".to_string(),
            grad_norm_mean: Some(0.5),
            grad_norm_max: Some(1.5),
            weight_norm: Some(3.0),
            update_ratio: Some(1e-3),
            nonfinite_batches: 2,
            distance_from_init: Some(0.1),
            cosine_to_init: Some(0.99),
            distance_from_previous: None,
        };
        let parameter = ParameterEpochStats {
            node_id: "conv".to_string(),
            name: "weight".to_string(),
            is_buffer: false,
            shape: vec![4, 3, 3, 3],
            numel: 108,
            l2_norm: Some(3.0),
            mean: Some(0.0),
            std: Some(0.3),
            min: Some(-1.0),
            max: Some(1.0),
            near_zero_ratio: Some(0.01),
            histogram: vec![1, 2, 3],
        };
        let channel = ChannelVector {
            node_id: "conv".to_string(),
            name: "weight".to_string(),
            is_buffer: false,
            reduction: ChannelReduction::OutNorm,
            values: vec![1.0, 2.0, 3.0, 4.0],
        };
        let snapshot = |epoch, is_init| WeightSnapshot {
            epoch,
            is_init,
            is_fixed: true,
            is_best: false,
            precision: SnapshotPrecision::Fp16,
            bytes: 1000,
        };
        let process = TrainingProcess {
            epoch: 1,
            train_loss: 0.5,
            val_loss: 0.5,
            status: TrainingJobStatus::Running,
            metrics: None,
            epoch_elapsed_time: std::time::Duration::from_millis(10),
            total_elapsed_time: std::time::Duration::from_millis(10),
            learning_rate: Some(0.1),
            model_stats: Some(ModelStats {
                layers: vec![layer.clone()],
                parameters: vec![parameter.clone()],
                channels: vec![channel.clone()],
                grad_norm_mean: Some(0.7),
                grad_norm_max: Some(2.0),
            }),
            snapshots: vec![snapshot(0, true), snapshot(1, false)],
        };
        let job = entities::training::JobId::new("job-a").unwrap();
        repo.insert_epoch(&job, 1, &process).await.unwrap();

        let layers = repo.fetch_layer_stats(&model()).await.unwrap();
        assert_eq!(layers[0].epoch, 1);
        assert_eq!(layers[0].values, vec![layer]);
        let parameters = repo.fetch_parameter_stats(&model(), None).await.unwrap();
        assert_eq!(parameters[0].values, vec![parameter]);
        let channels = repo.fetch_channel_vectors(&model(), "conv").await.unwrap();
        assert_eq!(channels[0].values, vec![channel]);
        let snapshots = repo.fetch_snapshots(&model()).await.unwrap();
        assert_eq!(
            snapshots.snapshots,
            vec![snapshot(0, true), snapshot(1, false)]
        );
        assert_eq!(snapshots.total_bytes, 2000);

        let history = repo.fetch_history(&model()).await.unwrap();
        assert_eq!(history.epochs[0].grad_norm_mean, Some(0.7));
        assert_eq!(history.epochs[0].grad_norm_max, Some(2.0));
    }

    #[test]
    fn decode_rejects_broken_length() {
        assert!(decode_f32_le(&[0, 0, 0]).is_err());
        assert_eq!(
            decode_f32_le(&encode_f32_le(&[1.0, f32::NAN]))
                .unwrap()
                .len(),
            2
        );
    }
}
