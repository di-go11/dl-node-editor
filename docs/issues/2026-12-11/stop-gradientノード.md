# feat:勾配を止めるノード(StopGradient)を足す

前提: 「[複数の出力と複数のloss](./複数の出力と複数のloss.md)」の後に入れる。出力が 1 つのままだと、勾配を止める使い道がほとんどない(止めた先より前の層が学習されなくなるだけ)。

## 問題点

グラフを枝分かれさせて出力ごとに loss をかけると、どの loss の勾配も、枝が分かれた点から幹(共通の部分)に流れる。次のような実験ができない。

- **補助タスクの影響の切り分け**: 補助 loss が効いたのが「幹の特徴が良くなったから」か「その枝が学習しただけ」かを、勾配を止めた構成と比べて確かめる(アブレーション)
- **プロービング**: 幹の特徴を変えずに、その特徴からある情報(境界・ドメインなど)をどれだけ取り出せるかを測る
- **品質・不確かさの推定ヘッド**: 推定ヘッドの学習で、本体の予測を歪めない
- **自己教師あり学習**(SimSiam / BYOL 系): 片方の枝で勾配を止めないと表現が崩壊する

## 方針

**入力をそのまま出力し、逆伝播では勾配を通さないノード `StopGradient` を足す。**

- forward は `x.detach()` を返す。値も形も変わらない
- 学習するパラメータを持たない(checkpoint の重みにも影響しない)
- ポートは他の 1 入力の層と同じ(入力 `x`、出力 `y`)。種類は特徴マップでもトークン列でもよい(`any`)

```
input → [幹] ─┬→ [主ヘッド] → 出力0 → loss_main   (幹と主ヘッドが学習される)
              └→ [StopGradient] → [補助ヘッド] → 出力1 → loss_aux   (補助ヘッドだけが学習される)
```

## 設計

新しい層の種類を 1 つ足す作業になる。直近で足した Upsample と同じ場所を触る。

### proto(`model_graph.proto`)

```proto
message StopGradientSpec {}

message NodeSpec {
    oneof params {
        ...
        ConcatSpec concat = 10;
        StopGradientSpec stop_gradient = 11;
    }
}
```

ポート名の表(ファイル先頭のコメント)では「それ以外: x → y」に含まれるので、表は変えなくてよい。

### C++(ai-engine)

| ファイル | 変更 |
|---|---|
| `entities/.../model_graph/layers/StopGradientSpec.hpp`(新規) | 空の構造体 |
| `NodeSpec.hpp` | variant に `StopGradientSpec` を足す |
| `NodePorts.hpp` | `x` → `y` |
| `NodeShapeRules.hpp` | 入力の形をそのまま返す |
| `NodeSpecFields.hpp` | フィールドなし(fingerprint・archive で種類名だけ書く) |
| `infrastructure/torch_func/TorchStopGradientLayer.{hpp,cpp}`(新規) | `forward` は `inputs[0].detach()`。`parameters()` は空 |
| `TorchLayerBuilder.cpp` | `StopGradientSpec` → `TorchStopGradientLayer` |
| `api/grpc/TrainingProtoMapper.cpp` | `kStopGradient` の写し |
| `checkpoint/.../ModelGraphArchive.cpp` | 種類名の読み書き(フィールドなし) |

- 評価(`NoGradGuard` の中)では、`detach` は何もしないのと同じ。評価の結果は変わらない
- fingerprint はノードの種類を含むので、StopGradient を足したグラフは別のモデルになる(いまの動作どおり)

### Rust(api)

| ファイル | 変更 |
|---|---|
| `entities/src/model/layer.rs` | `StopGradient` の種類を足す |
| `adapters/src/http/dto/layer.rs` | DTO(`{"type": "stop_gradient"}`) |
| `adapters/src/model/graph_json.rs` | DB に保存する JSON の `Stored*` に足す |
| `adapters/src/training/to_proto/layer.rs` | proto への写し |
| `openapi/openapi.yaml` | 層の種類に `stop_gradient` を足す |

### フロントエンド

| ファイル | 変更 |
|---|---|
| `entity/node-catalog/entries/stop-gradient.ts`(新規) | カタログのエントリ。説明文に「値はそのまま、逆伝播では勾配を通さない。ここより前の層は、この先の loss では学習されない」と書く |
| `entity/node-catalog/entries/index.ts` | 登録 |
| `entity/model-graph/node-spec.ts` | proto の JSON との変換 |
| `entity/validation/rules/channel-consistency.ts` | チャンネル数をそのまま通すノードとして扱う |
| `api/schema.d.ts` | openapi から作り直す |

### 検証: 学習されない層の警告(新規)

StopGradient を置くと、どの loss からも勾配が届かない層ができうる。例: 主出力の経路に誤って置くと、そこより前の層がまったく学習されない。エラーにはならず、学習が進まないだけなので気づきにくい。

フロントの整合性チェックに、次のルールを足す(`entity/validation/rules/` に新規)。

- パラメータを持つノード(Conv2D・BatchNorm・Linear など)ごとに、「StopGradient を通らずに、どれかの Output まで行ける経路」があるかを調べる
- なければ **warning**: 「このノードには、どの loss からも勾配が届かないため学習されません」
- warning にするのは、わざと固定したい構成(プロービングで幹を固定する)もありうるため

C++ 側には足さない。学習自体は正しく動く(勾配が `undefined` の重みを optimizer は飛ばす)ので、止める理由がない。

## テスト

- C++
  - `TorchStopGradientLayer`: forward の値が入力と同じ。`y.sum().backward()` で、StopGradient より前のパラメータの勾配が `undefined` のまま
  - 形の推論: 入力の形がそのまま出力の形になる
  - `TrainingProtoMapper` / `ModelGraphArchive`: 写しと読み書きの往復
  - 2 出力のグラフ(主出力と、StopGradient を挟んだ補助出力)で 1 ステップ学習し、補助 loss だけを重み 1、主 loss を重み 0 にしたとき、幹の重みが変わらず補助ヘッドの重みが変わる
- Rust: DTO・`graph_json`・proto への写し
- フロント: カタログ・proto の JSON との変換、学習されない層の警告(主出力の経路に置いたとき出る、補助出力の経路だけなら出ない)

## 決めること

1. **勾配反転(Gradient Reversal Layer)も同時に入れるか**: ドメイン敵対的学習(DANN)で使う、勾配の符号を反転して係数 λ をかけるノード。StopGradient と同じ「値はそのまま、勾配だけ加工する」ノードなので、`GradientScaleSpec { double scale; }`(1 = そのまま、0 = 止める、-λ = 反転)という 1 種類にまとめる手もある。ただし、まとめると「止める」の意図がグラフから読みにくくなるので、**StopGradient はこのまま別に作り、勾配反転は必要になったら別の種類として足す**のがよいと考えている
2. **学習されない層の警告を、パラメータを持たないノードにも出すか**: 出しても学習には関係ないので、パラメータを持つノードだけでよいと考えている

## 完了条件

- エディタで StopGradient を置いたグラフを保存・学習でき、補助出力の loss が幹の重みを変えないことを確かめられる
- 主出力の経路に置いたとき、学習されない層の警告が出る
- 既存のテストと、上で足したテストが通る
