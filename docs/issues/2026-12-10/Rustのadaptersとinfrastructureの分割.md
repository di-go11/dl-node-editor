# refactor: Rust の adapters クレートを adapters(入口)と infrastructure(外部への接続)に分ける

## 問題点

`apps/backend/api/crates/adapters` に、性質の違う 2 種類のコードが混ざっている。

- **外から呼ばれる側(入口)**: HTTP の router・handler・DTO
- **外を呼ぶ側(usecases の port の実装)**: SQL のリポジトリ、C++ への gRPC クライアント、proto との変換、ファイル保存、UUID 生成

同じクレートなので、handler から SQL や gRPC クライアントを直接呼ぶコードを書いても、コンパイルが通ってしまう。依存の向き(handler → usecase → port → 実装)を守れているかは、レビューで見るしかない。

また、C++(ai-engine)では `adapter` と `infrastructure` を分けているが、Rust にはこの区別がない。両方を触るときに用語が揃わない。

## 方針

- **新しいクレート `crates/infrastructure` を作り、外を呼ぶ側のコードを移す。** adapters には入口(HTTP)だけを残す
- **クレートで分ける(adapters の中のディレクトリにはしない)。** adapters が infrastructure に依存しないので、handler から SQL・gRPC を直接呼ぶとコンパイルエラーになる
- **proto の生成(`build.rs`)も infrastructure に移す。** 生成コード(`pb`)を使うのが gRPC クライアントだけになるため。`build.rs` は生成コードを使うクレートに置く必要がある(`include_proto!` は自分のクレートの `OUT_DIR` しか読まない)
- **ファイルの移動とパスの書き換えだけにする。** 中身の変更(名前の変更、処理の整理)は、この issue では行わない。差分を「移動だけ」にして、レビューと切り戻しを簡単にするため
- **機能の作業とは別のブランチで行う。** `feat/DataDeleter`(重みファイルとデータセットの削除)が終わってから始める

### この変更で変わること・変わらないこと

| | 内容 |
|---|---|
| 変わる | `crates/infrastructure` が増える。`crates/adapters` は HTTP だけになる |
| 変わる | `server/src/main.rs` の `use`(`adapters::SqliteTrainingRepository` → `infrastructure::SqliteTrainingRepository` など) |
| 変わる | `build.rs` と `src/migrations` の場所 |
| 変わらない | entities・usecases のコード、HTTP の API、proto、DB のスキーマ、C++ 側 |

## 設計

### 依存の向き

```
server ──→ adapters ─────────→ usecases ──→ entities
   └────→ infrastructure ──┘
```

- adapters と infrastructure はお互いに依存しない
- 両方を知っているのは server(組み立て役)だけ

### 振り分け(`crates/adapters/src` の今のファイル)

| 今の場所 | 移動先 | 理由 |
|---|---|---|
| `http/`(config, router, handler, state, dto) | adapters に残す | 入口 |
| `training/recording_workers.rs` | adapters に残す | バックグラウンドで usecase を起動する側(入口)。`ProgressRecordingScheduler` の実装でもあるので、迷ったら未決事項を参照 |
| `build.rs`、`lib.rs` の `pub mod pb` | infrastructure | 生成コードを使うのは gRPC クライアントだけ |
| `capabilities/`(grpc_capability_provider, try_from, error) | infrastructure | gRPC クライアント |
| `training/grpc_*.rs`、`training/to_proto/`、`training/from_proto.rs`、`training/error.rs` | infrastructure | gRPC クライアントと proto 変換 |
| `training/sql/`、`dataset/sql/` | infrastructure | SQL のリポジトリ |
| `checkpoint/`(gRPC の `RemoveCheckpoint` クライアント) | infrastructure | gRPC クライアント |
| `database.rs`、`src/migrations/` | infrastructure | DB 接続とマイグレーション(`sqlx::migrate!("./src/migrations")` のパスはクレートからの相対なので、そのまま動く) |
| `dataset/dataset_saver.rs`(`FileDatasetSaver`)、`dataset/error.rs` | infrastructure | ファイルシステムへの保存 |
| `training/uuid_generator.rs`、`dataset/uuid_generator.rs`、`utils/` | infrastructure | ID 生成の port の実装 |
| `model/graph_json.rs` | infrastructure | DB に保存する ModelGraph の JSON の形(HTTP の DTO とは独立。`sql_recorder.rs` のコメント) |

### 注意が要る箇所

- **`http/handler.rs` が `utils::uuid_generator::generate_uuid` を使っている。** アップロードされた zip の一時ファイル名(`dataset-upload-<uuid>.zip`)のため。adapters は infrastructure に依存しないので、そのままでは使えない。次のどちらかにする(移動のときに決める)
    - handler の中で `uuid::Uuid::now_v7()` を直接呼ぶ(一時ファイル名なので port を通す必要はない)
    - 一時ファイルの作成ごと `FileDatasetSaver` 側に寄せる(中身の変更になるので、別の issue にする)
- **`Cargo.toml` の依存を分ける。** infrastructure: `prost`・`tonic`・`tonic-prost`・`sqlx`・`uuid`・`zip`・`chrono`、`[build-dependencies]` の `tonic-prost-build`。adapters: `axum`・`serde`・`serde_json`・`futures-*`。両方で使うもの(`tokio`・`thiserror`)は両方に書く
- **`pub(crate)` の見え方が変わる。** 今は同じクレート内なので `pub(crate)` で足りていたものが、server から使うために `pub` が必要になることがある。必要なものだけ `pub` にし、`lib.rs` の `pub use` に並べる

### 手順

1. `crates/infrastructure` を作る(`Cargo.toml`、空の `lib.rs`)。ワークスペースは `members = ["crates/*"]` なので追加の登録は要らない
2. `build.rs`・`pb`・`migrations`・`database.rs` を移し、`cargo build` が通ることを確かめる
3. gRPC・SQL・ファイル・UUID のコードを機能ごと(capabilities → dataset → training → checkpoint)に移し、そのつど `cargo build` と `cargo test` を通す
4. `server/src/main.rs` の `use` を書き換える
5. adapters の `Cargo.toml` から使わなくなった依存を消す

## テスト

- 新しいテストは書かない。既存のテスト(SQL のリポジトリのテストなど)を、コードと一緒に infrastructure へ移す
- `cargo test --workspace` が移動前と同じ件数で通ること

## 完了条件

- `crates/adapters` に `sqlx`・`tonic`・`prost` への依存がない
- `crates/adapters` から `infrastructure` を参照していない(`Cargo.toml` に書いていない)
- `cargo build --workspace` と `cargo test --workspace` が通る。テストの件数が移動前と同じ
- 起動して、学習の開始・停止・進捗、データセットのアップロード、モデル一覧が今までどおり動く

## 未決事項

- `recording_workers.rs` を adapters に置くか server に置くか。usecase を起動する側なので adapters を第一案にする。ただ、中身がチャネルとタスクの起動だけなら、組み立て役の server に置く方が自然かもしれない
- クレート名。`infrastructure` を第一案にする(C++ 側のディレクトリ名に合わせる)

## 前提

- [重みファイルとデータセットの削除](../2026-12-09/重みファイルとデータセットの削除.md)(`feat/DataDeleter`)が終わってから始める
- 今後 proto を使うクレートが infrastructure 以外にも増えたら、`build.rs` と `pb` を専用のクレート(`crates/proto`)に切り出すことを検討する
