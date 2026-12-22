# feat:Attention(Self-Attention・Transformer)の層を足す

`apps/backend/ai-engine/docs/issues/model-graph-dag-tasks.md` の「E. 層の追加 / 第 3 段」を具体化したもの。

## 問題点

いまのノードは CNN の層(Conv2D・Pooling・BatchNorm・Upsample など)だけで、研究で比べたい Self-Attention や Transformer を組み込んだモデルを GUI で作れない。

- CNN のボトルネックに Self-Attention を挟む(Non-local、TransUNet のような構成)
- 画像をパッチに分けて Transformer で処理する(ViT / SETR のような構成)
- baseline(CNN のみ)と提案手法(Attention あり)を、同じ条件・同じシードで比べる(`docs/notes/torch.md`)

`NodePorts.hpp` にはポートの定義だけがあり、`PortShape.hpp` にはトークン列の形状 `TokenSequenceShape`、`PortKinds.hpp` には `PortKind::Tokens` がすでにある。層そのものがまだない。

## 方針

**トークン列 `(N, L, D)` を扱う層を 7 種類足し、特徴マップとの変換の層で CNN の層とつなげるようにする。**

```
input → [Conv …] → [PatchEmbedding] → [PositionalEncoding] → [TransformerEncoderLayer] × n → [TokensToFeatureMap] → [Conv …] → output
                  (特徴マップ → トークン列)                                                 (トークン列 → 特徴マップ)
```

| 層 | ポート | パラメータ | 中身 |
|---|---|---|---|
| PatchEmbedding | x(特徴マップ)→ y(トークン列) | in_channels, embed_dim, patch_size | Conv2d(k = s = patch_size)で埋め込み、`(N, D, H/p, W/p)` を `(N, L, D)` に並べ替える |
| TokensToFeatureMap | x(トークン列)→ y(特徴マップ) | height, width | `(N, L, D)` を `(N, D, height, width)` に並べ替える。`height × width = L` |
| PositionalEncoding | x(トークン列)→ y(トークン列) | encoding_type(learned / sinusoidal), num_tokens, embed_dim | 位置の情報を足す。learned は学習するパラメータ `(1, L, D)`、sinusoidal は sin / cos の固定値 |
| LayerNorm | x(any)→ y(any) | num_features, eps | トークン列は D 方向、特徴マップは画素ごとに C 方向で正規化する |
| SelfAttention | x(トークン列)→ y(トークン列) | embed_dim, num_heads, dropout, bias | multi-head attention(query = key = value = x) |
| MultiHeadAttention | query, key, value(トークン列)→ y(トークン列) | embed_dim, num_heads, dropout, bias | query と key / value を別につなぐ(Cross-Attention)。3 つに同じ出力をつなげば SelfAttention と同じ |
| TransformerEncoderLayer | x(トークン列)→ y(トークン列) | embed_dim, num_heads, feedforward_dim, dropout, activation_type(ReLU / GELU), norm_first | Self-Attention + 全結合 2 層 + 残差接続 + LayerNorm の 1 ブロック |

あわせて次の 2 つを変える。

- **`ActivationType` に GELU を足す**(Transformer で標準の活性化関数)
- **Add をトークン列にも使えるようにする**(残差接続 `x + Attention(x)` を、個別の層から組めるようにする)。ポートはもともと `any` だが、形状の規則が特徴マップしか受け付けていなかった
- **Linear のポートを `any` にする**: 形状の規則はもともとトークン列(D に作用する)を受け付けていたが、ポートの種類が `feature` だったため、トークン列をつなぐと種類の検証で拒否されていた。fingerprint にポートの種類は含まれないので、既存の checkpoint には影響しない

### 決めたこと

1. **TokensToFeatureMap の大きさはパラメータで持つ**: トークン列の形状 `(L, D)` からは縦横が決まらない。学習でも推論でも画像は `data_spec` の大きさにリサイズしてから入れる(大きさが変わらない)ので、パラメータの `height` / `width` で十分。形状推論で `height × width = L` を確かめる
2. **PatchEmbedding は H と W が patch_size で割り切れることを必須にする**: 割り切れないと端が捨てられ、TokensToFeatureMap で元の格子に戻せなくなるため
3. **TransformerEncoderLayer は libtorch の `torch::nn::TransformerEncoderLayer` を使わず、MultiheadAttention・Linear・LayerNorm を組み合わせて作る**: C++ の API には `batch_first` と `norm_first` がない。ViT で標準の pre-norm(`norm_first = true`)を選べるようにするため。LayerNorm の eps は PyTorch の既定値 1e-5 に固定する
4. **MultiheadAttention には `(L, N, D)` に転置して渡す**: C++ の `torch::nn::MultiheadAttention` には `batch_first` がない。層の外から見える形は `(N, L, D)` にそろえる
5. **sinusoidal の位置エンコーディングはパラメータにもバッファにもしない**: checkpoint は `parameters()` だけを保存するので、固定値は forward で入力の形から計算する(device・dtype も入力に合わせる)。sinusoidal では `num_tokens` を確認に使わない(どの長さにも使える)
6. **`embed_dim` は `num_heads` で割り切れること**: proto の写し(C++ の mapper・Rust の検証)と形状推論の両方で確かめる
7. **checkpoint の `kModelGraphArchiveVersion` は上げない**: 種類を末尾に足すだけで、既存の読み書きの形は変わらない(上げると v3 の checkpoint が「古いフォーマット」として読めなくなる)
8. **GUI では、ヘッダの特徴抽出手法「Transformer」を選べるようにする**: Transformer の文脈では、既存の CNN の層と新しい層の両方を使える(CNN と Attention を混ぜた構成が主な使い道のため)。CNN の文脈はいまのまま

### 対象外

- **TransformerDecoderLayer**: decoder に入れる query(DETR の object query のような学習する入力)を作るノードと、「出力は 1 つ」の制限を外す設計([複数の出力と複数のloss](../2026-12-11/複数の出力と複数のloss.md))が先に要る。Cross-Attention 自体は MultiHeadAttention で組める。`NodePorts.hpp` の定義は残す
- **attention mask・key padding mask**: 画像のパッチは長さがそろっているので不要
- **Concat のトークン列対応**: 結合する方向(L か D か)の決め方が別に要る
- **Attention の重み(どこに注目したか)の可視化**: 別の issue にする

## 設計

層を 1 種類足すときに触る場所は、Upsample や StopGradient の issue と同じ。

### proto(`model_graph.proto`)

```proto
message NodeSpec {
    oneof params {
        ...
        ConcatSpec concat = 10;
        PatchEmbeddingSpec patch_embedding = 11;
        TokensToFeatureMapSpec tokens_to_feature_map = 12;
        PositionalEncodingSpec positional_encoding = 13;
        LayerNormSpec layer_norm = 14;
        SelfAttentionSpec self_attention = 15;
        MultiHeadAttentionSpec multi_head_attention = 16;
        TransformerEncoderLayerSpec transformer_encoder_layer = 17;
    }
}

enum ActivationType { ...; ACTIVATION_TYPE_GELU = 5; }
enum PositionalEncodingType { POSITIONAL_ENCODING_TYPE_UNSPECIFIED = 0; POSITIONAL_ENCODING_TYPE_LEARNED = 1; POSITIONAL_ENCODING_TYPE_SINUSOIDAL = 2; }
```

ファイル先頭のポート名の表に MultiHeadAttention(query, key, value → y)を足す。

### C++(ai-engine)

| ファイル | 変更 |
|---|---|
| `layers/*Spec.hpp`(新規 7 つ)、`PositionalEncodingType.hpp`(新規) | Spec の構造体 |
| `ActivationType.hpp` | `GELU` を末尾に |
| `NodeSpec.hpp` | variant の末尾に 7 つ |
| `NodeSpecFields.hpp` | `NodeKind` 10〜16、`nodeKindTag`、`visitSpecFields` |
| `NodePorts.hpp` | 前方宣言を消し、include した型の定義として使う |
| `NodeShapeRules.hpp` | 7 つの規則。Add をトークン列にも対応させる |
| `infrastructure/torch_func/Torch*Layer.{hpp,cpp}`(新規 7 つ) | 層の実装 |
| `TorchActivationLayer.cpp` | GELU |
| `TorchLayerBuilder.cpp` | Spec → 層 |
| `api/grpc/TrainingProtoMapper.cpp` | 写しと範囲の確認 |
| `checkpoint/.../ModelGraphArchive.cpp` | `readLayer` の分岐、`static_assert` の要素数 |

### Rust(api)

| ファイル | 変更 |
|---|---|
| `entities/src/model/layer.rs` | 7 つの Spec、`PositionalEncodingType`、`ActivationType::Gelu`、`validate` |
| `adapters/src/http/dto/layer.rs` | DTO |
| `adapters/src/model/graph_json.rs` | DB に保存する JSON の `Stored*` |
| `adapters/src/training/to_proto/{layer,model}.rs` | proto への写し |
| `openapi/openapi.yaml` | 層の種類と GELU |

### フロントエンド

| ファイル | 変更 |
|---|---|
| `entity/node-catalog/entries/*.ts`(新規 7 つ) | カタログのエントリ。カテゴリ「Attention」 |
| `entity/node-catalog/entries/index.ts`、`node-type.ts` | 登録、カテゴリの追加 |
| 既存のエントリ | 文脈に `{ 2d, transformer }` を足す |
| `entity/editor-context/editor-context.ts` | Transformer を選べるようにする |
| `entity/model-graph/node-spec.ts` | `NODE_KINDS` |
| `entity/node-catalog/entries/activation.ts` | GELU |
| `entity/validation/rules/channel-consistency.ts` | トークン列の D をチャンネル数として追跡する |
| `infrastructure/http/rust-training-request.ts` | Rust の形のスキーマと enum の接頭辞 |
| `api/schema.d.ts` | openapi から作り直す |

## テスト

- C++
  - 層ごと: forward の出力の形が形状推論の結果と一致する。PatchEmbedding → TokensToFeatureMap の往復で並び(画素の位置)が保たれる。sinusoidal の位置エンコーディングがパラメータを持たない
  - 形状推論: 割り切れない patch_size、`height × width ≠ L`、`embed_dim` の不一致、`num_heads` で割り切れない、特徴マップを SelfAttention につなぐ、トークン列どうしの Add
  - `TrainingProtoMapper` / `ModelGraphArchive`: 写しと読み書きの往復
  - CNN + Transformer のグラフで `TorchModel` を作り、1 ステップ学習して loss が有限で、Attention の層の重みが変わる。checkpoint に書いて読み戻すと出力が一致する
- Rust: 範囲の検証、DTO・`graph_json`・proto への写し
- フロント: カタログの健全性(既存のテストが全エントリに走る)、トークン列のチャンネル数の追跡

## 完了条件

- エディタの Transformer の文脈で、CNN と Attention を混ぜたグラフを組み、学習を始められる
- 既存のテストと、上で足したテストが通る
