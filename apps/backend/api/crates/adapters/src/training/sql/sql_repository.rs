use sqlx::SqlitePool;
#[derive(Clone)]
pub struct SqliteTrainingRepository {
    // training/sql と model/sql の両方から使うため、adapters の中に公開する
    pub(crate) pool: SqlitePool,
}

impl SqliteTrainingRepository {
    pub fn new(pool: SqlitePool) -> Self {
        Self { pool }
    }
}
