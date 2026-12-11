# feat:モデルの出力を複数にし、出力ごとに loss を付けて合計から逆伝播する

## 問題点

いまは、モデルの出力も loss も 1 つずつしか持てない。

| 場所 | いまの制限 |
|---|---|
| `model_graph.proto` の `ModelGraph.outputs` | 「当面 1 つだけ」。`GraphValidation.cpp` が 1 つ以外をエラーにする |
| `training.proto` の `StartTrainingRequest.loss` | `LossConfig` が 1 つだけ |
| `TorchModel` | `forward` が `outputs.at(0)` だけを返す。`trainStep` は loss を 1 つ受け取る |
| フロントの Output ノード | 予約 ID `__output__` の 1 つだけ。loss は学習設定フォームで 1 つ選ぶ |
| DB(`training_config`) | `loss_type` / `loss_gamma` / `loss_alpha` の列が 1 組だけ |

このため、次のような構成が組めない。

- 補助ヘッド(deep supervision): デコーダの途中からも予測を出し、それぞれに loss をかける
- 1 つの出力に、CE と Dice のように性質の違う loss を重み付きで足す(いまは Combo の CE + Dice だけ)

### もう 1 つの問題: loss ごとに受け取る値が違う

いまの loss は、受け取ることを期待する値が種類ごとに違う。

| loss | 受け取る値 |
|---|---|
| CrossEntropy | logits(中で softmax をかける) |
| Dice / Focal / Combo / Boundary | softmax の後の確率(中でかけない) |

このままでは、1 つの出力に CE と Dice をかけると、どちらかに合わない値が入る。複数の loss を組み合わせる前に、受け取る値をそろえる必要がある。

## 方針(ユーザーと合意済み)

1. **グラフの出力を複数にし、各出力に loss を付ける。** 1 つの出力に複数の loss を付けてもよい
2. **loss ごとに重みを持つ(既定値 1.0)。** 逆伝播するのは重み付きの合計 `total = Σ wᵢ · lossᵢ`
3. **すべての loss が logits を受け取る。** Dice / Focal / Combo / Boundary は、中で softmax をかけるように変える。モデルの最後に Softmax は置かない

### 決めたことの補足

- loss は「どの出力にかけるか」を出力の番号(`ModelGraph.outputs` の添字)で指す。グラフと loss は同じリクエストで送るので、番号がずれることはない
- **`outputs[0]` を主出力とする。** 評価(mIoU・混同行列など)と推論は主出力だけで行う。ほかの出力は学習のためだけにある
- 表示する loss(`train_loss` / `val_loss`)は、逆伝播するのと同じ重み付きの合計にする。loss ごとの内訳は、この issue では出さない(下の「決めること」3)

## 設計

### 1. proto

`model_graph.proto`

- `outputs` のコメントの「当面 1 つだけ」を「1 つ以上。`outputs[0]` が主出力で、評価と推論に使う」に変える
- メッセージの形は変えない

`training.proto`

```proto
// loss を 1 つ、モデルの出力 1 つにかける。
message LossTerm {
    uint32 output_index = 1; // model_graph.outputs の添字
    double weight = 2;       // 送る側が必ず埋める(未設定だと 0.0 になり、この loss が効かない)。既定値は 1.0
    LossConfig config = 3;
}

message StartTrainingRequest {
    ...
    reserved 4;          // 旧 loss(1 つだけ)。losses に置き換えた
    reserved "loss";
    ...
    repeated LossTerm losses = 16; // 1 つ以上
}
```

- 旧 `loss = 4` は残さず予約にする。Rust と C++ は同じリポジトリで同時にデプロイするので、互換の経路は作らない
- `ValidateModelGraph` の違反の場所に `losses[1].output_index` のような形を足す(下の「検証」)

### 2. C++(ai-engine)

#### loss を logits 受け取りにそろえる(段階 1。ほかの変更と独立)

| ファイル | 変更 |
|---|---|
| `DiceLoss.cpp` | 先頭で `predicted.softmax(1)` をとってから、いまの計算をする |
| `FocalLoss.cpp` | `log(pt)` を `log_softmax` から計算する(`softmax` の後に `log` をとるより数値的に安定する) |
| `ComboLoss.cpp` | **変更なし**。CE 項に使っている Focal(γ=0, α=1)は、上の変更で logits から `-log_softmax` をとる形になり、CE と同じ値になる。Dice 項も上の変更で中で softmax をかける。コメントだけ直す |
| `BoundaryLoss.cpp` | 先頭で `softmax(1)` をとる |
| `LossType.hpp` / `LossConfig.hpp` のコメント | 「softmax で活性化したものだけ受け付ける」を「logits を受け取る」に直す |
| `tests/loss_function_test.cpp` | 確率を渡しているテストを logits を渡す形に直す。「logits を渡すと、確率を渡していたときの旧実装と同じ値になる」ことを確かめるテストを足す |

これで、モデルの最後の Softmax は不要になる(あると softmax が二重にかかる)。

##### Focal の計算

いまは「確率と one_hot の積の和 → `clamp_min(1e-8)` → `log`」の順で計算している。これを、`log_softmax` から正解クラスの値を取り出す形に変える。

```cpp
at::Tensor logpt = predicted.log_softmax(1)
                       .gather(1, safeTarget.unsqueeze(1))
                       .squeeze(1);              // [N,H,W]
at::Tensor pt = logpt.exp();
at::Tensor perPixelLoss = -_alpha * (1.0 - pt).pow(_gamma) * logpt;
```

- `softmax` の後に `log` をとると、確率が 0 に近いところで桁が落ちる。`log_softmax` なら落ちないので、`clamp_min` も要らない
- `oneHot` と `_numClasses` は Focal では使わなくなる

##### テストの直し方

いまのテストは、one_hot などの確率を `predicted` に渡している。これを `logits = probs.clamp_min(1e-6).log()` に置き換えて渡す。`softmax(log p) = p` なので、旧実装の期待値をほぼそのまま使える(`clamp_min` の分だけずれるので、許容誤差は少し広げる)。

あわせて、次のテストを足す。

- Combo(α=1)が CrossEntropy と同じ値になる(Combo の CE 項が Focal(γ=0, α=1)で正しく CE になっていることの確認)
- logits に定数を足しても(`logits + 5`)、どの loss も値が変わらない(中で softmax をかけていることの確認)

#### ドメイン

`StartTrainingCommand`

```cpp
struct LossTerm
{
    std::size_t outputIndex;
    double weight;
    LossConfig config;
};

// LossConfig loss;  → 置き換え
std::vector<LossTerm> losses;
```

`LossTerm` は `entities/domain-objects/LossTerm.hpp` に置く(`LossConfig` と同じ層)。

#### グラフの検証

| ファイル | 変更 |
|---|---|
| `GraphValidation.cpp` | `outputs.size() != 1` のエラーを `outputs.empty()` のエラーに変える。同じ出力ポートを 2 回指すこともエラーにする(同じ値を 2 回出す意味がない。loss を 2 つかけたいなら `LossTerm` を 2 つにする) |
| `GraphShapeInference.cpp` | いま `outputs.at(0)` だけにかけている形の検査(出力チャンネル数 = クラス数)を、すべての出力にかける。補助ヘッドの解像度が入力と違うと loss の計算で失敗するので、高さ・幅も主出力と同じであることを確かめる(補助ヘッドはグラフの中で Upsample してから Output につなぐ) |

#### loss の検証(新規)

`checkLossTerms(const std::vector<LossTerm> &, std::size_t outputCount)` を entities に作り、`checkTrainingJobPreconditions()` と `ValidateModelGraph` から呼ぶ。

- `losses` が 1 つ以上
- `outputIndex < outputCount`
- `weight` が有限で 0 以上(0 は「一時的に切る」用途で許す)
- **すべての出力に loss が 1 つ以上付いている。** loss のない出力は勾配が流れず、無駄な計算になるだけなので、付け忘れとみなしてエラーにする

違反は `model_graph_mismatch` と同じく応答の violations で返す(場所は `losses[i]`)。

#### 学習・評価

| ファイル | 変更 |
|---|---|
| `IModel` / `TorchModel` | `forwardAll(input) -> std::vector<at::Tensor>`(`outputs` の順)を足す。`forward(input)` は `forwardAll(input)[0]` を返す(評価・推論は今のまま主出力を使う)。`_output` を `std::vector<ResolvedPort> _outputs` に |
| 新規 `adapters/impl/WeightedLossSum`(または `CompositeLoss`) | `LossTerm` ごとの `ILoss` と重みを持ち、`compute(const std::vector<at::Tensor> &outputs, const at::Tensor &target) -> at::Tensor` で `Σ wᵢ · lossᵢ(outputs[outputIndexᵢ], target)` を返す。torch の関数は `ILoss` の中にあるので、ここは `at::Tensor` の足し算だけ |
| `TorchModel::trainStep` | `ILoss &` の代わりに上の合計を受け取り、`forwardAll` の結果に適用して `backward()` する |
| `TorchModelTrainer` | `ILoss` の代わりに上の合計を持つ |
| `TorchModelEvaluator` | `val_loss` は `forwardAll` + 上の合計で計算する。指標(argmax・混同行列)は主出力(`[0]`)だけで計算する |
| `TrainingJob.cpp` | `lossFactory->create` を `LossTerm` ごとに呼んで合計を組み立てる |
| `TrainingProtoMapper.cpp` | `toLoss` を `toLossTerms(request.losses())` に。`weight` / `output_index` をそのまま写す |
| `ConfigReader.cpp`(CLI の JSON) | `loss_type` などの平らなキーを、`losses: [{ output_index, weight, loss_type, gamma, alpha }]` の配列に変える。`configs/*.json` も直す |

#### checkpoint・再開

- `ModelGraphArchive` と `ModelGraphFingerprint` は、すでに `outputs` を全部書いている。変更は不要
- 出力を足したグラフは fingerprint が変わるので、別のモデルとして扱われる(今の動作どおり)
- 最後に Softmax を置いた既存のモデルは、段階 1 の後に再開すると softmax が二重にかかる。グラフは同じなので再開は止まらない。研究用の既存モデルは作り直す前提にし、フロントの警告で知らせる(下の「フロントエンド」)

### 3. Rust(api)

#### entities

- `TrainingConfig.loss: Loss` を `losses: Vec<LossTerm>` に変える
- `LossTerm { output_index: u32, weight: f64, loss: Loss }`
- `validate` に C++ と同じ規則(1 つ以上・`output_index < model_graph.outputs.len()`・重みが有限で 0 以上・全出力に loss)を足す。フィールドの場所は `losses[1].weight` の形にする。`Loss` 自体の検査(`loss.gamma` など)は `losses[1].gamma` の形に変わる
- `StartTrainingConfig` / `ResumeTrainingConfig` も同じく `losses` に

#### adapters

| ファイル | 変更 |
|---|---|
| `http/dto/training_config.rs` | `LossConfigDto` を `LossTermDto { output_index, weight, loss }` の配列にする。`weight` は省略可(省略なら 1.0)にするか必須にするかは下の「決めること」2 |
| `training/to_proto/training.rs` | `losses` を `repeated LossTerm` に写す |
| `training/grpc_training_starter.rs` | 違反の場所の文字列に `losses[i]` を足す |
| `training/sql/sql_recorder.rs` / `sql_model_reader.rs` | 新しいテーブルに読み書きする |
| `openapi` | `loss` を `losses` の配列に。モデルの履歴(`model_history`)で返す設定も同じく |

#### DB(migration `0007_training_loss_terms.sql`)

```sql
CREATE TABLE training_config_losses (
    job_id       TEXT    NOT NULL REFERENCES training_config(job_id),
    position     INTEGER NOT NULL,  -- losses の並び順
    output_index INTEGER NOT NULL,
    weight       REAL    NOT NULL,
    loss_type    TEXT    NOT NULL,  -- cross_entropy / mse / dice / focal / combo / boundary
    loss_gamma   REAL,              -- focal
    loss_alpha   REAL,              -- focal, combo
    PRIMARY KEY (job_id, position)
);

-- 既存の run は「出力 0 に重み 1.0 の loss が 1 つ」として移す
INSERT INTO training_config_losses (job_id, position, output_index, weight, loss_type, loss_gamma, loss_alpha)
SELECT job_id, 0, 0, 1.0, loss_type, loss_gamma, loss_alpha FROM training_config;

ALTER TABLE training_config DROP COLUMN loss_type;
ALTER TABLE training_config DROP COLUMN loss_gamma;
ALTER TABLE training_config DROP COLUMN loss_alpha;
```

- `DROP COLUMN` は SQLite 3.35 以降で使える(sqlx 同梱の SQLite は満たす。確認する)
- モデルの削除(`sql_model_remover.rs`)で、このテーブルの行も消す

### 4. フロントエンド

#### Output ノードを複数にする

- Output ノードを複数置けるようにする。ID は予約の `__output__`(主出力)と、`__output_1__`、`__output_2__` …(補助出力)にする。`RESERVED_NODE_IDS` は前方一致で判定する
- Output ノードに `name`(表示名。例: `main`、`aux1`)を持たせ、学習設定フォームで loss の行き先として表示する
- サイドバーから Output を追加できるようにする(Input は 1 つのまま)。主出力の `__output__` は消せない
- proto への変換: `__output__` を `outputs[0]`、補助出力を ID の番号順に `outputs[1..]` にする。読み込みはその逆
- `summaryTemplate` を `'logits → loss'` のまま、説明文の「当面 1 つだけ」「argmax でクラスに変換」を「主出力(Output)だけを評価に使う」に直す

#### 学習設定フォーム

- loss を 1 つ選ぶ欄を、loss の表(行を追加・削除できる)に変える。1 行 = 行き先の出力(`name` で選ぶ)・loss の種類とパラメータ・重み
- 新しく Output ノードを足したら、その出力に CrossEntropy・重み 1.0 の行を自動で足す(全出力に loss が必要なため。消すのは自由で、消したら検証でエラーになる)
- `TrainingSettings.loss` を `losses: LossTerm[]` に。`proto-json` の変換と JSON スキーマも同じく

#### 検証

| ファイル | 変更 |
|---|---|
| `validate-training.ts` | C++・Rust と同じ規則を足す(1 つ以上・行き先の出力がある・重み ≥ 0・全出力に loss) |
| `output-activation.ts` | 判定を逆にする。**どの loss でも**、Output の直前に Softmax / Sigmoid があれば警告(二重 softmax)。loss の種類ごとの分岐はなくなる |
| `loss.ts` | `LossInput` の `probabilities` を消す(全部 `logits`。MSE だけ `raw` のまま)。コメントの表を直す |
| `config-violations.ts` | `losses[i].*` の場所を、フォームの該当行に対応させる |
| `check-integrity.ts` | Output が複数あることを前提に、各出力が何かにつながっているかを見る |

#### 学習の進捗・履歴

- `train_loss` / `val_loss` は重み付きの合計になる。グラフの見出しを「loss(合計)」に変える程度でよい
- 履歴の画面で、その run の loss の構成(行き先・種類・重み)を表示する

## 段階

1. **loss を logits 受け取りにそろえる**(C++ の loss とテスト、フロントの `output-activation.ts` / `loss.ts`)。ほかと独立なので先に入れられる
2. **proto と C++**: `LossTerm`、複数出力の検証・形の検査、`forwardAll`、合計の loss、`ConfigReader`。CLI で補助ヘッド付きのグラフが学習できることを確かめる
3. **Rust**: entities・DTO・proto への変換・migration・openapi
4. **フロント**: 複数の Output ノード、loss の表、検証、履歴の表示

2〜4 は proto を変えるので、まとめてデプロイする(段階 2 だけをデプロイすると、Rust が旧 `loss = 4` を送り、C++ は `losses` が空でエラーにする)。

## テスト

- C++
  - `loss_function_test`: 各 loss に logits を渡したときの値(段階 1)
  - グラフの検証: 出力 0 個・同じポートを 2 回・補助出力のチャンネル数や高さ・幅が違う、がエラーになる。出力 2 個が通る
  - `checkLossTerms`: 0 個・範囲外の `output_index`・負の重み・loss のない出力、がエラーになる
  - 合計: 出力 2 つ・loss 3 つ(出力 0 に CE と Dice、出力 1 に CE)で、`Σ wᵢ · lossᵢ` と一致する。重み 0 の項は勾配に効かない
  - `TorchModel::forwardAll`: `outputs` の順に返す。`forward` は `[0]` と同じ
  - `TrainingProtoMapper`: `losses` の写し
- Rust
  - entities の検証(上と同じ規則とフィールドの場所)
  - DTO の JSON(`losses` の配列、`weight` の扱い)
  - migration: 既存の行が `output_index = 0`・`weight = 1.0` で移る。記録して読み戻すと同じになる
- フロント
  - Output ノードの追加・削除と proto への変換(並び順)
  - loss の表と検証、`output-activation` の新しい判定

## 決めること

1. **Output ノードの並び順の決め方**: 上では「`__output__` が主出力、ほかは ID の番号順」にした。補助出力の順に意味はない(loss は番号で指すだけ)ので、これで足りると考えている。主出力を後から別の Output に切り替えたい場合は、ID の付け替えで対応する
2. **`weight` を省略できるか**(Rust の DTO): proto は未設定だと 0.0 になるので、Rust で必ず埋める。HTTP の JSON で省略を許して 1.0 にするか、必須にするか。フロントは常に送るので、必須にするほうが単純
3. **loss ごとの内訳を進捗に出すか**: `StreamProgressResponse` に `repeated double train_loss_terms` などを足せば、項ごとの推移をグラフにできる。DB(`training_epochs`)の形も変わるので、この issue では出さず、別の issue にするのがよいと考えている
4. **loss 自体をグラフのノードにするか**: 今回は「グラフ = モデル」「loss = 学習設定」の分け方を変えず、loss は学習設定フォームで出力を選ぶ形にした。エディタ上で Output → Loss ノードとつなぐ見た目にしたい場合は、モデルの保存形式(DB の `model_graph`)と学習設定の分け方から見直す必要がある

## 完了条件

- 補助ヘッドを持つグラフ(例: SegNet のデコーダの途中から Upsample → Output)で、出力ごとに loss を付けて学習が完走する
- 1 つの出力に CE と Dice を付けた構成で学習が完走し、モデルの最後に Softmax がなくても Dice が正しく下がる
- `train_loss` / `val_loss` が重み付きの合計になり、評価の指標は主出力で計算される
- 既存の run の設定が、履歴の画面で「出力 0・重み 1.0 の loss 1 つ」として表示される
- 既存のテストと、上で足したテストが通る
