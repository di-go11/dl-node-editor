# feat:色空間の変換と、clip limit を学習できる CLAHE と、γ を学習できるガンマ補正のノードを足す

前提: 「[Attention(Self-Attention・Transformer)の層の追加](../2026-12-21/Attention(Self-Attention・Transformer)の層の追加.md)」の後に入れる(proto の番号を 18〜20 で使うため)。

[パラメータグループごとの学習率](../2026-12-11/パラメータグループごとの学習率.md)・[stop-gradientノード](../2026-12-11/stop-gradientノード.md)・[複数の出力と複数のloss](../2026-12-11/複数の出力と複数のloss.md)は、まだ実装されていない。この issue はそれらがなくても入れられるように設計する。それらと関わる点は「(…が入った後)」と書いておく。

## 問題点

画像を Lab に変換し、L チャンネルに CLAHE をかけると、暗い所や白飛びに近い所の模様(テクスチャ)が見やすくなることは、手元の実験で確かめた。ただし、いまは次の 2 つができない。

1. **GUI のグラフの中で色の前処理を組めない**: 前処理はグラフの外(OpenCV で事前に変換した画像)で行うしかない。そのため「生の RGB」「固定の CLAHE」「RGB と CLAHE の concat」を、同じ条件・同じシードで切り替えて比べにくい
2. **CLAHE のハイパーパラメータ(clip limit)を、精度が上がる方向に調整できない**: 手で選んだ値(OpenCV の `clipLimit = 2.0` など)は「人が見て見やすい」値であって、モデルの精度にとって最適とは限らない。グリッドサーチは 1 回の学習が重く、場所ごとに値を変えることもできない

## 方針

**微分可能な前処理のノードを 3 種類足し、検出器・セグメンテーションのモデルとつないで、loss の逆伝播で前処理のパラメータも学習する。**

| 層 | ポート | パラメータ | 中身 |
|---|---|---|---|
| ColorSpaceConvert | x(特徴マップ, C = 3)→ y(特徴マップ, C = 3) | target(当面は LAB だけ) | sRGB(0〜1)を Lab に変換する。学習するパラメータはない |
| Clahe | x(特徴マップ)→ y(特徴マップ, 同じ形) | channel, tile_grid_rows, tile_grid_cols, num_bins, clip_limit, learnable, clip_limit_mode, smoothness_weight | 指定した 1 チャンネルに CLAHE をかける。`learnable = true` なら clip limit を学習する(局所的な補正) |
| Gamma | x(特徴マップ)→ y(特徴マップ, 同じ形) | channel, gamma, learnable | 指定した 1 チャンネルを `x^γ` にする。`learnable = true` なら γ(1 個)を学習する(画像全体の明るさのカーブ) |

```
input → [ColorSpaceConvert(LAB)] → [Clahe(channel = 0, learnable)] → [Gamma(channel = 0, learnable)] → [Conv …] → output
```

固定の CLAHE・ガンマ(`learnable = false`)も同じノードで表せるので、比べたい構成をすべてグラフの組み替えで作れる(下の「実験の組み方」)。

Clahe と Gamma は役割が違う。Clahe はタイルごとに「その場所でよく出る明るさの範囲」を引き伸ばす。Gamma は画像全体で「暗い所をどれだけ持ち上げるか(γ < 1 で持ち上げ、γ > 1 で沈める)」を決める。

### 先行研究との関係

前処理を微分可能にして、検出器と end-to-end で学習する手法は既にある。論文では次のものと比べて、何が新しいかを示す。

- **IA-YOLO**(Image-Adaptive YOLO, AAAI 2022): ホワイトバランス、ガンマ、コントラスト、トーンカーブ、シャープネス、霧除去を微分可能なフィルタにし、小さな CNN が画像ごとにそれらのパラメータを推定する。検出 loss だけで学習する
- **GDIP-YOLO**: IA-YOLO の発展版。複数のフィルタの出力をゲートで重み付けして混ぜる
- **Zero-DCE**(CVPR 2020): ピクセルごとの輝度カーブを推定する低照度補正
- **HDRNet**: bilateral grid を使って、場所ごとに変わる色変換を軽い計算で学習する

この issue の位置づけは「**局所的なヒストグラム平坦化(CLAHE)を Lab の L に対して微分可能にしたもの**」。上の手法はどれも大域的なフィルタか、ピクセルごとのカーブであり、タイルごとのヒストグラムに基づく変換は扱っていない。Gamma ノードは IA-YOLO のガンマフィルタと同じもの(画像ごとに変えない版)なので、新しさではなく比較の対象として使う(下の構成 7)。

### 決めたこと

1. **ヒストグラムは三角カーネルのソフトヒストグラムにする**: 普通のビン分け(画素をどのビンに入れるか)は、値に対する勾配がほぼどこでも 0 になる。三角カーネル(各画素を隣り合う 2 つのビンに、距離に応じた重みで分ける)なら、重みが値の一次式になるので微分できる。画素 1 つにつき 2 回の `scatter_add` で済み、ガウスカーネルのように「画素数 × ビン数」のメモリを使わない
2. **clip limit の意味は OpenCV の `clipLimit` に合わせる**: 「各ビンの上限 = 一様分布のときの高さ × clip_limit」とする。手元の実験で使った値(2.0 など)を、そのまま初期値に使える
3. **clip limit は `1 + softplus(raw + b)` で表し、`raw` を学習する**: 1 より小さいと平坦化しすぎて意味がなくなり、負の値は定義できないため。`b = softplus⁻¹(clip_limit − 1)` は spec の `clip_limit` から決まる定数で、`raw` の初期値は 0 にする(初期状態で spec の `clip_limit` と一致する)
   - 定数 `b` を外に出すのは、**weight decay の向きを「初期値に戻す」にするため**。optimizer の weight decay は `raw` を 0 に引き寄せる。`b` を含めて `raw` にすると、どのノードでも clip limit が `1 + softplus(0) ≈ 1.69` に引き寄せられ、spec と関係のない値に偏る。`b` を外に出せば「手で選んだ初期値から離れすぎない」という自然な事前分布になる
   - `b` は spec から計算できるので、checkpoint には保存しない(保存するのは `raw` だけ)
   - weight decay をまったくかけたくない場合は、パラメータグループが入った後、グループごとに weight decay を 0 にする機能を足して対応する(この issue の対象外)
4. **クリップは普通の `min` にする**(滑らかな min にしない): `min(h, L)` は、クリップされたビン(h > L)で L に対する勾配が 1 になる。あふれた分の合計 `Σ relu(h − L)` も L で微分できる。境目での不連続が学習を不安定にした場合にだけ、softplus を使った滑らかな min に変える
5. **タイルの大きさは学習しない**: グリッドの数は離散値なので、spec で固定する。グリッドの違いを比べたいときは、ノードを並べてグラフで比べる
6. **ノードの中は fp32 で計算する**: 累積和と三角カーネルの重みは、bf16 だと誤差が大きい。forward の中で autocast を切り、入力を float にして計算し、最後に入力の dtype に戻す
7. **「元の画像と CLAHE の結果の混ぜ具合 α」は持たせない**: RGB(または Lab)と CLAHE の出力を Concat して次の Conv に入れれば、混ぜ方は Conv が学習する(下の構成 3)。同じことをノードの中でもやる必要はない
8. **Lab の出力は 0〜1 前後にそろえる**: `L / 100`、`a / 128`、`b / 128` を出力する。CLAHE は 0〜1 の値を受け付けるので、L はそのまま渡せる
9. **ノード名は `Clahe`**: 学習しない場合(`learnable = false`)も同じノードで表すので、OpenCV と同じ名前にする。カタログの説明文に「clip limit を学習できる」と書く
10. **タイルごとの clip limit には、隣のタイルとの差に正則化をかける**(下の「正則化」): タイルごとに独立に学習すると、隣り合うタイルで値が大きく違い、補間しても境目に明るさの段差が出るおそれがあるため。重みは spec の `smoothness_weight` で指定する
11. **ガンマ補正は ColorSpaceConvert のオプションにせず、独立したノード `Gamma` にする**。理由は 2 つある
    - **Gamma の直後に同じチャンネルの Clahe を置くと、γ の効果がほぼ打ち消される**。ヒストグラム平坦化の出力は「タイルの中で何番目に明るいか(順位)」で決まり、値そのものによらない。`x^γ` は明るさの順番を変えない(単調増加)ので、順位も変わらない。γ が影響するのは「どのビンが clip limit で頭打ちになるか」だけになり、勾配も弱い。ColorSpaceConvert に入れると、必ず Clahe より前に来てしまう。独立したノードなら、Clahe の後(平坦化した分布をさらに曲げる)や、Clahe と並列の枝に置ける
    - Lab の式の中の立方根の指数(1/3)を学習可能にすると、黒の近くの直線の区間とつながらなくなる。また a・b も同じ関数で計算しているので、a・b まで変わってしまう。Lab は標準のまま出し、その後で L だけにガンマをかける方が、意味がはっきりする
12. **γ は `exp(raw + ln γ₀)` で表し、`raw` を学習する**(γ₀ = spec の `gamma`、`raw` の初期値は 0)。clip limit と同じく、weight decay が「初期値に戻す」向きに働く。exp にするのは、γ が常に正になり、「γ を 2 倍にする」と「γ を半分にする」が `raw` で対称(±ln 2)になるため

### 対象外

- **画像ごと・場所ごとに clip limit を変える(入力に応じて変える)構成**: 下の「第 2 段」として別の issue にする。この issue の Clahe はパラメータを入力として受け取らない
- **Lab → RGB の逆変換、HSV・YCbCr など他の色空間**: 必要になったら `ColorSpace` の enum に足す
- **IA-YOLO にある他のフィルタ(ホワイトバランス、シャープネスなど)**: CLAHE とガンマの効果を確かめてから考える
- **Lab の定数(白色点・RGB → XYZ の行列・立方根の指数)を学習可能にすること**: 上の「決めたこと」11 のとおり、明るさのカーブは Gamma ノードで扱う
- **画像ごとに γ を変える構成**: clip limit と同じく第 2 段で扱う
- **テクスチャ特徴(LBP・Gabor など)を取る層**: テクスチャを取る役割は、後ろの Conv が担う。手作りの特徴と比べたくなったら別の issue にする
- **見えにくい箇所だけで精度を測る評価**: 下の「実験の組み方」に必要性を書いておく。評価(evaluator)の変更は別の issue にする

## 設計

層を 1 種類足すときに触る場所は、StopGradient や Attention の issue と同じ。

### proto(`model_graph.proto`)

```proto
message NodeSpec {
    oneof params {
        ...
        TransformerEncoderLayerSpec transformer_encoder_layer = 17;
        ColorSpaceConvertSpec color_space_convert = 18;
        ClaheSpec clahe = 19;
        GammaSpec gamma = 20;
    }
}

// ----色の前処理----
// 入力は sRGB を 0〜1 にした画像(データの読み込みで BGR → RGB、/ 255 にしたもの)を想定する。

enum ColorSpace {COLOR_SPACE_UNSPECIFIED = 0; COLOR_SPACE_LAB = 1;}

// RGB (N, 3, H, W) を、target の色空間 (N, 3, H, W) に変換する。学習するパラメータはない。
// LAB: D65 白色点。出力は (L / 100, a / 128, b / 128)。
message ColorSpaceConvertSpec {
    ColorSpace target = 1;
}

enum ClipLimitMode {CLIP_LIMIT_MODE_UNSPECIFIED = 0; CLIP_LIMIT_MODE_GLOBAL = 1; CLIP_LIMIT_MODE_PER_TILE = 2;}

// 1 チャンネルに CLAHE(タイルごとのヒストグラム平坦化 + クリップ)をかける。他のチャンネルはそのまま通す。
// channel の値は 0〜1 であること(外れた値は 0〜1 に切り詰める)。H は tile_grid_rows で、W は tile_grid_cols で割り切れること。
message ClaheSpec {
    int64 channel = 1;          // 平坦化するチャンネル(Lab の L なら 0)
    int64 tile_grid_rows = 2;   // OpenCV の tileGridSize に相当
    int64 tile_grid_cols = 3;
    int64 num_bins = 4;         // 2 以上。1 タイルの画素数 / num_bins(1 ビンあたりの平均画素数)が 64 以上になる値を勧める(OpenCV は 256)
    double clip_limit = 5;      // OpenCV の clipLimit と同じ意味。1 より大きいこと。learnable なら初期値
    bool learnable = 6;         // false なら clip_limit で固定(学習するパラメータを持たない)
    ClipLimitMode clip_limit_mode = 7; // learnable のとき、clip limit を全タイル共通にするか、タイルごとに持つか。learnable でなければ UNSPECIFIED
    double smoothness_weight = 8; // 隣り合うタイルの clip limit の差にかける正則化の重み。0 以上。
                                  // learnable かつ PER_TILE のときだけ 0 以外を指定できる(それ以外で 0 以外なら付け間違いとして拒否する)
}

// 1 チャンネルにガンマ補正 y = x^γ をかける。他のチャンネルはそのまま通す。
// γ < 1 で暗い所を持ち上げ、γ > 1 で沈める。channel の値は 0〜1 であること(外れた値は [1e-3, 1] に切り詰める)。
// Lab の a・b のように負の値をとるチャンネルには使えない。
message GammaSpec {
    int64 channel = 1;   // 補正するチャンネル(Lab の L なら 0)
    double gamma = 2;    // 0 より大きいこと。learnable なら初期値。未指定(0)は付け間違いとして拒否する
    bool learnable = 3;  // false なら gamma で固定(学習するパラメータを持たない)
}
```

ポート名の表は「それ以外: x → y」に含まれるので変えない。ポートの種類の表には「特徴マップだけ: ColorSpaceConvert, Clahe, Gamma」を足す。

### C++(ai-engine)

#### ColorSpaceConvert の forward(RGB → Lab)

1. sRGB → linear RGB: `v ≤ 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055)^2.4`
2. linear RGB → XYZ: D65 の 3×3 行列。白色点 (0.95047, 1.0, 1.08883) で割る
3. `f(t) = t > δ³ ? t^(1/3) : t / (3δ²) + 4/29`(δ = 6/29)
4. `L = 116 f(Y) − 16`、`a = 500 (f(X) − f(Y))`、`b = 200 (f(Y) − f(Z))`。出力は `(L / 100, a / 128, b / 128)`

**`torch::where` の NaN に注意**: `where` は両方の枝を計算するので、`t = 0` のとき `t^(1/3)` の勾配(無限大)× 0 で NaN になる。立方根の枝には `t.clamp_min(δ³)` を渡す。2.4 乗の枝も同様に `clamp_min(0.04045)` を渡す。

#### Clahe の forward

記号: K = num_bins、gy × gx = タイルの数(T)、P = 1 タイルの画素数。

1. **取り出し**: `v = x[:, channel].clamp(0, 1)` を (N, gy, H/gy, gx, W/gx) から (N, T, P) に並べ替える
2. **ソフトヒストグラム**: `pos = v · K − 0.5`、`k0 = floor(pos)`、`w1 = pos − k0`、`w0 = 1 − w1`。`k0` と `k0 + 1` に `w0` と `w1` を `scatter_add` する(端のビンは範囲内に切り詰める)。P で割って `h`(N, T, K)、合計 1 にする
   - `k0` は勾配を持たないが、`w0` と `w1` は v の一次式なので、v に勾配が流れる
3. **クリップと再分配**: `L = clip / K`(clip は (1) か (T))。`h_c = min(h, L)`、`excess = Σ_k relu(h − L)`、`h' = h_c + excess / K`
   - OpenCV はあふれた分を繰り返し再分配するが、ここでは 1 回の一様な再分配にする(再分配した後に上限を少し超えるビンが出るが、勾配の計算が単純になる)
4. **累積分布**: `F = cumsum(h', dim = K)`(N, T, K)。ビン k の右端での値
5. **値の変換**: 画素ごとに `F` を線形補間する。`f(v) = F[k−1] + (v·K − k) · (F[k] − F[k−1])`(k = floor(v·K)、F[−1] = 0)
   - F にも v にも勾配が流れる
6. **タイル間の双線形補間**: 画素ごとに、近い 4 つのタイルの中心の `f` を、位置による重みで混ぜる(画像の端では最寄りのタイルに切り詰める)。近いタイルの番号と重みは H・W・グリッドだけで決まるので、forward のたびに入力の形から計算し、パラメータにもバッファにもしない
   - 全タイルぶんの変換を計算すると T × 画素数のメモリを使うので、4 つのタイルの `F` だけを `gather` する
7. **書き戻し**: 出力の `channel` を `f(v)` に置き換え、他のチャンネルは入力のまま返す

メモリの目安: N = 8、512 × 512、K = 64 で、ヒストグラムは N × T × K(無視できる)、画素ごとの中間値は 4 タイル × 数個の float。Conv 1 層ぶんより小さい。ヒストグラムは `scatter_add`、値の変換は `gather` で計算するので、**計算量とメモリは画素数でほぼ決まり、K にはほとんど依存しない**。

#### 正則化(隣り合うタイルの clip limit の差)

`learnable = true` かつ `PER_TILE` のとき、タイル (r, c) の clip limit を `c[r][c] = 1 + softplus(raw[r][c] + b)` として、次の項を loss に足す。

```
R = smoothness_weight × (1 / |E|) × Σ_{(i, j) ∈ E} (c_i − c_j)²
E = 上下左右に隣り合うタイルの組(横: gy × (gx − 1) 組、縦: (gy − 1) × gx 組)
```

- **二乗の差**(L2)にする。絶対値の差(Total Variation)は値を階段状にそろえようとするが、ここで欲しいのは「なだらかに変わる」ことなので L2 が合う。勾配も 0 で連続になる
- **組の数 |E| で割る**。グリッドの大きさを変えても、`smoothness_weight` の効き方が変わらないようにするため
- **差は clip limit(`1 + softplus` をかけた後)で取る**。`raw` で取ると、softplus の傾きが小さい所(clip limit が 1 に近い所)で差が小さく見積もられるため
- グリッドが 1 × 1 のときは組がないので R = 0
- R は入力画像によらず、パラメータだけで決まる。fp32 で計算する

##### ノードが loss に項を足す仕組み(新規)

いまの `TorchModel::trainStep` は `loss.lossOut(prediction, target)` の値だけを `backward` している。層が loss に項を足す仕組みはない。次のように足す。

| ファイル | 変更 |
|---|---|
| `adapters/interfaces/ILayer.hpp` | `virtual std::vector<at::Tensor> regularizationLosses() const { return {}; }` を足す。既定は空なので、既存の層は変えなくてよい |
| `TorchClaheLayer` | `regularizationLosses()` で R を返す(`smoothness_weight = 0` なら空) |
| `infrastructure/torch_model/TorchModel.cpp` | `trainStep` で、`total = lossValue + Σ(全ノードの regularizationLosses())` を `backward` する。**戻り値(進捗に出す loss)は `lossValue`(タスクの loss)のまま**にする |

- 進捗の loss をタスクの loss のままにするのは、正則化のある構成とない構成で loss のグラフを比べられるようにするため。検証の loss(evaluator)もタスクの loss だけなので、それとも意味がそろう
- 正則化の値そのものは、この issue では進捗に出さない。学習した clip limit の値は `raw` から確かめられる
- 評価(`forward` だけ)では呼ばない
- (複数の出力と複数の loss が入った後)R は出力ごとの loss の重み付き和に 1 回だけ足す。出力の数だけ足さない

#### Gamma の forward

1. `v = x[:, channel].clamp(ε, 1)`(ε = 1e-3)
2. `γ = learnable ? exp(raw + ln γ₀) : γ₀`(γ₀ = spec の `gamma`、`raw` は (1)、初期値 0)
3. 出力の `channel` を `v^γ` に置き換え、他のチャンネルは入力のまま返す。fp32 で計算する(Clahe と同じく autocast を切る)

**ε で切り詰める理由**: `v^γ` は v = 0 で微分できない。
- γ に対する勾配は `v^γ · ln v` で、v = 0 だと `0 × (−∞)` で NaN になる
- v に対する勾配は `γ · v^(γ−1)` で、γ < 1 だと v → 0 で無限大になる。Gamma より前に Clahe(learnable)があると、この大きな勾配が clip limit に流れ込む

ε = 1e-3 は、8 bit 画像の 1 段階(1/255 ≈ 0.004)より小さいので、見た目にはほぼ影響しない。ε 未満の画素は ε になり、勾配は流れない。そのため `learnable` の初期状態(γ = 1)でも、ε 未満の値だけは入力と変わる。

#### ファイル

| ファイル | 変更 |
|---|---|
| `entities/.../model_graph/layers/ColorSpaceConvertSpec.hpp`(新規) | `ColorSpace target` |
| `entities/.../model_graph/layers/ClaheSpec.hpp`(新規) | 上の proto のフィールド |
| `entities/.../model_graph/layers/GammaSpec.hpp`(新規) | 上の proto のフィールド |
| `NodeSpec.hpp` | variant に 3 つを足す |
| `NodePorts.hpp` | どれも `x` → `y`。種類は特徴マップ |
| `NodeShapeRules.hpp` | ColorSpaceConvert: C = 3 を確かめ、形をそのまま返す。Clahe: `channel < C`、`H % gy == 0`、`W % gx == 0` を確かめ、形をそのまま返す。Gamma: `channel < C` を確かめ、形をそのまま返す |
| `NodeSpecFields.hpp` | fingerprint と archive のフィールド。既存の層(dropout・momentum も含めている)と同じく、すべてのフィールドを入れる。`clip_limit` は定数 `b` を決めるので、変えると同じ `raw` でも clip limit が変わる。別のモデルとして扱うのが正しい |
| `infrastructure/torch_func/TorchColorSpaceConvertLayer.{hpp,cpp}`(新規) | 上の forward。`parameters()` は空 |
| `infrastructure/torch_func/TorchClaheLayer.{hpp,cpp}`(新規) | 上の forward と正則化。`learnable` なら `raw`(GLOBAL は (1)、PER_TILE は (gy, gx)。初期値 0)を `register_parameter`。そうでなければ `parameters()` は空 |
| `infrastructure/torch_func/TorchGammaLayer.{hpp,cpp}`(新規) | 上の forward。`learnable` なら `raw`((1)、初期値 0)を `register_parameter`。そうでなければ `parameters()` は空 |
| `TorchLayerBuilder.cpp` | 3 つの spec から層を作る |
| `adapters/interfaces/ILayer.hpp` / `TorchModel.cpp` | 上の「ノードが loss に項を足す仕組み」 |
| `api/grpc/TrainingProtoMapper.cpp` | 写しと検証。Clahe: `num_bins ≥ 2`、`clip_limit > 1` で有限、`tile_grid_* ≥ 1`、`learnable` なら `clip_limit_mode` が UNSPECIFIED でない、`smoothness_weight` が有限で 0 以上、`learnable` かつ `PER_TILE` でないのに `smoothness_weight ≠ 0` なら拒否。ColorSpaceConvert: `target` が UNSPECIFIED でない。Gamma: `gamma > 0` で有限、`channel ≥ 0` |
| `checkpoint/.../ModelGraphArchive.cpp` | 種類名とフィールドの読み書き |

- `kModelGraphArchiveVersion` は上げない(種類を末尾に足すだけで、既存の読み書きの形は変わらない。Attention の issue と同じ)
- `learnable = true` の Clahe・Gamma は、パラメータを持つノードとして扱われる。checkpoint に `raw` が保存される。[学習済みの重みの行列・ベクトル表示](../2026-12-16/学習済みの重みの行列・ベクトル表示.md)でも、学習された値(`raw`)を見られる
- (パラメータグループが入った後)Clahe・Gamma のノードに、他の層と別の学習率を付けられる
- **再現性**: CUDA の `scatter_add` は atomic な加算なので、足す順番によって結果の下位ビットが変わりうる。いまは `use_deterministic_algorithms` を使っていないので、Conv(cuDNN)と同じ扱いでよい。同じシードで結果が大きく変わるようなら、ヒストグラムを `one_hot` と和で計算する方法(メモリは増えるが決定的)に切り替える

### Rust(api)

| ファイル | 変更 |
|---|---|
| `entities/src/model/layer.rs` | `ColorSpaceConvert`・`Clahe`・`Gamma` の種類と検証(C++ の mapper と同じ規則) |
| `adapters/src/http/dto/layer.rs` | DTO(`{"type": "color_space_convert", ...}`、`{"type": "clahe", ...}`、`{"type": "gamma", ...}`) |
| `adapters/src/model/graph_json.rs` | DB に保存する JSON の `Stored*` |
| `adapters/src/training/to_proto/layer.rs` | proto への写し |
| `openapi/openapi.yaml` | 層の種類を 3 つ足す |

### フロントエンド

| ファイル | 変更 |
|---|---|
| `entity/node-catalog/entries/color-space-convert.ts`(新規) | カタログのエントリ。`contexts: CONTEXTS_2D`。説明文に「入力は RGB(0〜1)。出力は L/100, a/128, b/128」と書く |
| `entity/node-catalog/entries/clahe.ts`(新規) | カタログのエントリ。既定値は channel 0、グリッド 8 × 8、num_bins 64、clip_limit 2.0、learnable true、GLOBAL、smoothness_weight 0.01(PER_TILE に切り替えたときに使う)。説明文に「clip_limit は OpenCV の clipLimit と同じ意味。learnable なら初期値」「smoothness_weight は隣り合うタイルの clip limit の差を抑える強さ」と書く |
| `entity/node-catalog/entries/gamma.ts`(新規) | カタログのエントリ。既定値は channel 0、gamma 1.0、learnable true。説明文に「γ < 1 で暗い所を持ち上げ、γ > 1 で沈める。0〜1 のチャンネル(Lab の L、RGB)に使う」と書く |
| `entity/node-catalog/entries/index.ts` | 登録 |
| `entity/model-graph/node-spec.ts` | proto の JSON との変換 |
| `entity/validation/rules/channel-consistency.ts` | ColorSpaceConvert は入力 3 チャンネルを要求し、3 を出す。Clahe・Gamma はチャンネル数をそのまま通し、`channel` が範囲内かを確かめる |
| `entity/validation/rules/gamma-before-clahe.ts`(新規) | Gamma の出力が直接 Clahe の入力につながり、両者の `channel` が同じなら **warning**: 「Gamma の直後に同じチャンネルの Clahe を置くと、γ の効果はほとんど打ち消されます(平坦化は明るさの順位で決まるため)。Gamma を Clahe の後ろに置くか、別の枝にしてください」。間に他のノードがある場合は調べない |
| `entity/validation/rules/clahe-bins.ts`(新規) | 1 ビンあたりの平均画素数 `(H / gy) × (W / gx) / num_bins` を計算し、32 未満なら **warning**: 「1 ビンあたりの画素が少ないため、ヒストグラムがばらつきます。num_bins を減らすか、グリッドを粗くしてください」。H・W は data_spec の画像の大きさ(Clahe より前で大きさが変わるなら、形状推論の結果) |
| `api/schema.d.ts` | openapi から作り直す |

- `clip_limit_mode` の欄は、`learnable` が true のときだけ表示する。`smoothness_weight` の欄は、`learnable` が true で `PER_TILE` のときだけ表示する
- 欄を表示しないとき、送る値は UNSPECIFIED・0 にする(隠れた欄の値が残ると、C++・Rust の検証で付け間違いとして拒否されるため)。欄に入力していた値はフロントの状態に残しておき、また表示したときに戻す
- (パラメータグループ・StopGradient が入った後)Clahe・Gamma は `learnable` のときだけ「パラメータを持つノード」として扱う(学習率のグループに入れられるか、「学習されない層」の警告の対象か)

## 実験の組み方(この issue で作れる構成)

| # | 構成 | グラフ |
|---|---|---|
| 1 | 生の RGB | input → [Conv …] |
| 2 | 固定の Lab + CLAHE(いまの手法) | input → ColorSpaceConvert → Clahe(learnable = false) → [Conv …] |
| 3 | RGB と固定の CLAHE の concat | input ─┬→ Concat → [Conv …]<br>　　　 └→ ColorSpaceConvert → Clahe(固定) ┘ |
| 4 | 学習する CLAHE(全タイル共通) | 2 の Clahe を learnable = true, GLOBAL |
| 5 | 学習する CLAHE(タイルごと) | 2 の Clahe を learnable = true, PER_TILE |
| 6 | 4 / 5 を concat で | 3 の Clahe を学習する |
| 7 | 学習するガンマだけ | input → ColorSpaceConvert → Gamma(channel = 0, learnable) → [Conv …] |
| 8 | 学習する CLAHE の後に学習するガンマ | input → ColorSpaceConvert → Clahe(learnable) → Gamma(channel = 0, learnable) → [Conv …] |

- **3 は意外と強いことが多い**ので、必ず比べる。4〜6 が 3 に勝てるかどうかで、「clip limit を学習することに意味がある」と言えるかが決まる
- **4 と 7 の比較で、局所的な補正(CLAHE)と画像全体のカーブ(ガンマ)のどちらが効くか**が分かる。8 が 4・7 の両方に勝てば、組み合わせに意味がある
- **学習した γ の読み方**: γ < 1 に動けば「暗い所を持ち上げた方が精度が上がる」、γ > 1 なら「明るい所の差を広げた方がよい」とモデルが判断したことになる。8 では Clahe の出力(ほぼ一様な分布)に対するカーブなので、7 とは意味が違う
- Gamma を Clahe の前に置く構成(Gamma → Clahe)は作らない。決めたこと 11 のとおり、γ の効果がほぼ打ち消される(フロントで warning を出す)
- 4 で学習した clip limit が初期値からほとんど動かない、またはどの初期値からも同じ値に収束するなら、「全画像で共通の値」はグリッドサーチと変わらない。その場合は第 2 段(入力に応じて変える)に進む
- **正則化の強さ**: 5 は `smoothness_weight` を 0・0.001・0.01・0.1 で比べる。0 のときに学習した clip limit の地図(タイルごとの値)が隣どうしで大きく違い、0.01 前後でそれがなだらかになって精度が落ちなければ、正則化に意味があると言える。大きすぎると全タイルが同じ値になり、4(GLOBAL)と同じになる
- 学習率: `raw` はパラメータが 1 つ(または T 個)しかなく、Conv の重みと同じ学習率では動きにくい、または動きすぎることがある。(パラメータグループが入った後)Clahe のノードだけ倍率を変えて試す(たとえば 10 倍)。それまでは、学習率を変えずに `raw` がどれだけ動くかを確かめる
- 段階的な学習:(パラメータグループが入った後)最初の数エポックは Clahe のグループの倍率を 0(固定)にし、後ろの層がある程度学習してから倍率を上げる。パラメータグループには「エポックで倍率を変える」機能がないので、固定で学習した checkpoint から再開して倍率を変える
- **評価**: 全体の mIoU に加えて、「物体の周りの輝度が低い(または局所的なコントラストが低い)画素」だけでの IoU を測りたい。「見えにくい箇所で精度が上がる」という主張を直接確かめるため。評価の変更は別の issue にする(対象外)
- **何を学習したかの可視化**: 学習した clip limit(PER_TILE ならタイルごとの地図)と、Clahe の出力画像を見られると、論文の図になる。重みの表示で `raw` の値は見られるが、`1 + softplus(raw)` に直した値や出力画像の表示は別の issue にする

## 第 2 段(別の issue): 入力に応じて clip limit を変える

全画像で共通の clip limit では、「暗い画像・暗い場所だけ強くかける」ことができない。IA-YOLO と同じく、小さな CNN の枝で clip limit を推定し、それを Clahe に入力する。

```
input ─┬→ ColorSpaceConvert → Clahe(clip ← 入力) → [Conv …] → output
       └→ [Conv → Pooling …](N, 1, gy, gx) ──┘
```

- Clahe に「clip limit を入力ポート `clip` から受け取る」モードを足す(または別の種類 `AdaptiveClahe` にする)。ポートの数が spec で変わるのを許すかは、そのときに決める
- 入力された値に `1 + softplus` をかけて clip limit にする
- Gamma も同じ形で、γ を入力ポートから受け取れるようにする(画像ごとに 1 個、または (N, 1, H, W) の地図で画素ごと。画素ごとにすると Zero-DCE に近くなる)
- 枝の出力の大きさ (gy, gx) を作るには、いまの Pooling(kernel・stride を指定する)で足りるが、AdaptiveAvgPool があると楽

## テスト

- C++
  - `TorchColorSpaceConvertLayer`: 代表的な色(黒・白・純色・灰色)で、OpenCV の `cvtColor(COLOR_RGB2Lab)`(float 入力)と、許容誤差の範囲で一致する。0 を含む入力で `backward` しても勾配に NaN が出ない
  - `TorchClaheLayer`
    - `learnable = false`・`num_bins = 256` で、OpenCV の `createCLAHE` の結果と大まかに一致する(再分配の方法が違うので、許容誤差は大きめにする)
    - clip_limit を非常に大きくすると、タイルごとの普通のヒストグラム平坦化に近づく
    - 指定したチャンネル以外は、入力と完全に一致する
    - `learnable = true` で `y.sum().backward()` すると `raw` の勾配が定義され、有限である。PER_TILE なら `raw` の形が (gy, gx)
    - 初期状態(`raw = 0`)の clip limit が spec の `clip_limit` と一致する。`learnable = true` の初期出力が `learnable = false` の出力と一致する
    - 正則化: `raw` がすべて同じなら R = 0。値を 1 か所だけ変えると、そのタイルと隣のタイルの `raw` に逆向きの勾配が出る。グリッドが 1 × 1 なら R = 0。`smoothness_weight = 0` なら `regularizationLosses()` が空
    - double の小さな画像で、`raw` と入力に対する勾配が、中心差分による数値微分と一致する(libtorch の C++ には `gradcheck` がないので、テストの中で差分を計算する。ビンの境目をまたぐと一致しないので、境目から離れた値を使う)
    - bf16 の autocast の中で呼んでも、出力が float で計算された結果と一致する
  - `TorchGammaLayer`
    - γ = 1 で、ε 以上の値は入力と一致する。γ = 0.5 で `sqrt` と一致する
    - 指定したチャンネル以外は、入力と完全に一致する
    - 初期状態(`raw = 0`)の γ が spec の `gamma` と一致する
    - 0 を含む入力で `backward` しても、`raw` と入力の勾配に NaN・無限大が出ない
    - `raw` と入力に対する勾配が、中心差分による数値微分と一致する
    - Gamma → Clahe(同じチャンネル、clip limit を非常に大きくする = クリップなし)で、γ を変えても出力がほぼ変わらない(順位で決まることの確認。フロントの warning の根拠)
  - `TorchModel::trainStep`: 正則化を持つ層があるとき、`backward` に R が含まれる(R だけを大きくすると `raw` の差が縮む)。戻り値はタスクの loss だけ(R を含まない)
  - 形の推論: C ≠ 3 の ColorSpaceConvert、`channel ≥ C` の Clahe・Gamma、H や W がグリッドで割り切れない Clahe を拒否する
  - `TrainingProtoMapper` / `ModelGraphArchive`: 写しと読み書きの往復。`learnable` の Clahe・Gamma の `raw` が checkpoint から復元される。GLOBAL や `learnable = false` で `smoothness_weight ≠ 0` を拒否する。`gamma ≤ 0` を拒否する
  - 小さなグラフ(ColorSpaceConvert → Clahe(learnable) → Gamma(learnable) → Conv)で数ステップ学習し、両方の `raw` が変わる
- Rust: DTO・`graph_json`・proto への写し・検証
- フロント: カタログ・proto の JSON との変換・チャンネル数の検証・1 ビンあたりの画素数の warning・Gamma → Clahe の warning(同じチャンネルなら出る、違うチャンネルや Clahe → Gamma なら出ない)・欄を隠したときに送る値(UNSPECIFIED・0)

## num_bins(ビンの数)の決め方

ビンの数 K は「1 タイルの明るさの分布を、何段階に分けて数えるか」。CLAHE はこの分布から明るさの変換カーブ(累積分布)を作るので、K は**カーブの細かさ**と**分布の数え方の安定さ**のトレードオフになる。計算量とメモリにはほとんど影響しない(`scatter_add` と `gather` で計算するため)。

目安は **1 ビンあたりの平均画素数 `P / K`**(P = 1 タイルの画素数)。

| 画像 | グリッド | P | K = 256 | K = 64 | K = 32 |
|---|---|---|---|---|---|
| 512 × 512 | 8 × 8 | 4096 | 16 画素 | 64 画素 | 128 画素 |
| 256 × 256 | 8 × 8 | 1024 | 4 画素 | 16 画素 | 32 画素 |

### K を大きくすると(ビンが細かい)

- 良い点: 変換カーブが細かくなる。たとえば暗いタイルで L が 0〜0.1 に集まっているとき、その範囲に入るビンは K = 64 なら約 6 個、K = 256 なら約 25 個。ビンが多いほど、暗い範囲の中でも「画素の多い明るさは大きく引き伸ばし、少ない明るさはあまり伸ばさない」という細かい調整ができる
- 悪い点: 1 ビンあたりの画素が少なくなり、ヒストグラムがばらつく。平均 n 画素のビンのカウントは、偶然だけで ±1/√n 程度ゆれる(16 画素で約 25%、64 画素で約 12%)。CLAHE はヒストグラムの高い所を強く引き伸ばすので、このゆれ(とくに暗い所のセンサーのノイズ)まで引き伸ばしてしまう
- 学習への影響: 出力は各ビンのカウントから計算されるので、カウントがばらつくと、clip limit と入力に対する勾配もばらつく(ミニバッチごとに向きが変わりやすい)

### K を小さくすると(ビンが粗い)

- 良い点: ヒストグラムが滑らかになり、ノイズを引き伸ばしにくい。勾配も安定する
- 悪い点: 変換カーブが粗くなる。ビンの中は直線で変換する(線形補間)ので、明るさが飛び飛びになる(バンディング)ことはない。ただし、1 つのビンの中にある明るさの違い(物体と背景の明るさが近いとき)は、すべて同じ倍率で伸ばされる。K が小さすぎると、CLAHE は「タイルごとの単純なコントラストの引き伸ばし」に近づく

### 提案

- **既定値は 64**。512 × 512・8 × 8 で 1 ビンあたり 64 画素になり、ゆれは約 12%。暗い範囲(L が 0〜0.1)にもビンが 6 個ほど入る
- **1 ビンあたりの平均画素数が 32 未満なら、フロントで warning を出す**(`clahe-bins.ts`)。画像が小さい、またはグリッドが細かいときは、K を減らすかグリッドを粗くする
- **OpenCV の結果と比べるときだけ 256 にする**。手元の実験(OpenCV、8 bit、256 段階)をこのノードで再現できるかを確かめるため。グラフどうしを比べるときは、K をそろえれば十分
- K を変えても、学習するパラメータの数は変わらない。ただし fingerprint には含まれるので、別のモデルとして扱われる

## 決めること

1. **num_bins の既定値を 64 にしてよいか**(上の「num_bins の決め方」)。warning の境目(1 ビンあたり 32 画素)もあわせて決める

## 完了条件

- エディタで ColorSpaceConvert・Clahe・Gamma を置いたグラフを保存・学習でき、`learnable = true` のとき clip limit と γ(`raw`)が学習で変わることを確かめられる
- 上の「実験の組み方」の構成 1〜8 を、エディタで組んで学習できる
- PER_TILE で `smoothness_weight` を大きくすると、学習後の隣り合うタイルの clip limit の差が小さくなることを確かめられる
- 既存のテストと、上で足したテストが通る
