-- テーブル生成後このファイルは編集不可. テーブルの整合性が保てなくなるため。
-- 層ごとの学習の状態と、重みのスナップショット
-- (docs/issues/2026-12-16/層ごとの勾配ノルムと重みのノルムの記録.md)。
-- 0008 より前のエポックには (A)〜(C) の行がない。
-- 値がない(勾配がない・初期の重みが分からない・NaN / Inf になった)ものは NULL。

-- (A) 層(ノード)ごとの値。パラメータを持つノードだけ。行の順(rowid)が層の並び順
CREATE TABLE layer_epoch_stats (
    job_id                 TEXT    NOT NULL,
    epoch                  INTEGER NOT NULL,
    node_id                TEXT    NOT NULL,
    grad_norm_mean         REAL,             -- バッチごとの ‖∇θ_n‖₂ の平均
    grad_norm_max          REAL,
    weight_norm            REAL,             -- ‖θ_n‖₂
    update_ratio           REAL,             -- 最後のバッチの ‖Δθ_n‖₂ / ‖θ_n‖₂
    nonfinite_batches      INTEGER NOT NULL, -- 勾配に NaN / Inf があったバッチの数
    distance_from_init     REAL,             -- ‖θ_n − θ_n(0)‖₂ / ‖θ_n(0)‖₂
    cosine_to_init         REAL,
    distance_from_previous REAL,             -- ‖θ_n − θ_n(前のエポック)‖₂ / ‖θ_n(前のエポック)‖₂
    PRIMARY KEY (job_id, epoch, node_id),
    FOREIGN KEY (job_id, epoch) REFERENCES training_epochs(job_id, epoch)
);

-- (B) パラメータ・buffer ごとの要約
CREATE TABLE parameter_epoch_stats (
    job_id          TEXT    NOT NULL,
    epoch           INTEGER NOT NULL,
    node_id         TEXT    NOT NULL,
    name            TEXT    NOT NULL, -- weight / bias / running_mean / running_var など
    is_buffer       INTEGER NOT NULL, -- 0 / 1
    shape           TEXT    NOT NULL, -- JSON の配列
    numel           INTEGER NOT NULL,
    l2_norm         REAL,
    mean            REAL,
    std             REAL,
    min             REAL,
    max             REAL,
    near_zero_ratio REAL,             -- |x| < 1e-3 の割合
    histogram       TEXT    NOT NULL, -- JSON の配列。[min, max] を等分した区間ごとの個数
    PRIMARY KEY (job_id, epoch, node_id, name),
    FOREIGN KEY (job_id, epoch) REFERENCES training_epochs(job_id, epoch)
);

-- (C) パラメータ・buffer ごとの、チャネルごとのベクトル
CREATE TABLE channel_epoch_vectors (
    job_id    TEXT    NOT NULL,
    epoch     INTEGER NOT NULL,
    node_id   TEXT    NOT NULL,
    name      TEXT    NOT NULL,
    is_buffer INTEGER NOT NULL, -- 0 / 1
    reduction TEXT    NOT NULL, -- values / out_norm
    vector    BLOB    NOT NULL, -- float32 のリトルエンディアン
    PRIMARY KEY (job_id, epoch, node_id, name),
    FOREIGN KEY (job_id, epoch) REFERENCES training_epochs(job_id, epoch)
);

-- (D) 保存した重みのスナップショット。ファイルは model_id ごとの置き場にあるので model_id で持つ。
-- 再開して同じエポックをもう一度学習したら、ファイルと行を上書きする。ファイルを消したら行も消す
CREATE TABLE weight_snapshots (
    model_id   TEXT    NOT NULL REFERENCES model(model_id),
    epoch      INTEGER NOT NULL, -- 終了したエポック数。学習開始前の初期の重みは 0
    job_id     TEXT    NOT NULL, -- 保存した run
    is_init    INTEGER NOT NULL,
    is_fixed   INTEGER NOT NULL,
    is_best    INTEGER NOT NULL,
    precision  TEXT    NOT NULL, -- fp32 / fp16
    bytes      INTEGER NOT NULL,
    created_at TEXT    NOT NULL,
    PRIMARY KEY (model_id, epoch)
);

-- モデル全体の勾配ノルム。0008 より前のエポックは NULL
ALTER TABLE training_epochs ADD COLUMN grad_norm_mean REAL;
ALTER TABLE training_epochs ADD COLUMN grad_norm_max REAL;

-- スナップショットの設定。run ごと(再開で変えられる)。0008 より前の run は保存していないので none
ALTER TABLE training_config ADD COLUMN snapshot_policy TEXT NOT NULL DEFAULT 'none'; -- fixed / none / fixed_and_best
ALTER TABLE training_config ADD COLUMN snapshot_precision TEXT NOT NULL DEFAULT 'fp32'; -- fp32 / fp16
ALTER TABLE training_config ADD COLUMN snapshot_best_min_interval INTEGER NOT NULL DEFAULT 5;
