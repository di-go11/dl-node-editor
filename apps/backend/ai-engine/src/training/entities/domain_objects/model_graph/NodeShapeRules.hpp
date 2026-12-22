#pragma once

#include "training/entities/domain_objects/model_graph/NodeSpec.hpp"
#include "training/entities/domain_objects/model_graph/PortShape.hpp"

#include <cstdint>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

// 各層の形状規則。「この層に、この形状が入ったら、何が出るか」を返す。
//
// inputs は、その層の入力ポート(nodePortsOf の inputPorts)と同じ順に並べた形状。
// 可変長ポートは使わない層だけを対象にしている(Add / Concat は層を実装するときに足す)。
// 入力の本数が合っていることは、ポートの検証(GraphValidation)が先に保証する。
// outputs は、nodePortsOf の outputPorts と同じ順に並べて返す。
//
// グラフ全体をたどる処理(GraphShapeInference)は、この規則を std::visit で引くだけにする。
// 層を足すときは、ここに規則を足すだけで済む。

struct ShapeResult
{
    std::vector<PortShape> outputs;
    std::string error; // 空なら成功。入力が規則に合わないときは、その理由を書く

    bool ok() const { return error.empty(); }

    static ShapeResult success(std::vector<PortShape> outputs)
    {
        return ShapeResult{std::move(outputs), {}};
    }
    static ShapeResult failure(std::string message)
    {
        return ShapeResult{{}, std::move(message)};
    }
};

namespace shape_rules_detail
{
    // 畳み込み・プーリングの出力サイズ: floor((in + 2p - d(k-1) - 1) / s) + 1
    //
    // 分子が負のときは C++ の整数除算が 0 に向かって切り捨てるため、floor にならない
    // (例: -1 / 2 = 0 になり、本来は無効なのに出力サイズ 1 になってしまう)。
    // そのため、分子が負のときは先に「出力サイズが 1 未満」として扱う。
    inline bool slidingWindowOutSize(int64_t in, int64_t kernel, int64_t stride,
                                     int64_t padding, int64_t dilation, int64_t &out)
    {
        if (stride < 1)
        {
            return false;
        }
        const int64_t span = in + 2 * padding - dilation * (kernel - 1) - 1;
        if (span < 0)
        {
            return false;
        }
        out = span / stride + 1;
        return true;
    }

    // Pooling / IndexedPooling 共通。チャンネル数は変わらない。
    inline bool pooledShape(const FeatureMapShape &in, int64_t kernel, int64_t stride,
                            int64_t padding, FeatureMapShape &out)
    {
        out.channels = in.channels;
        return slidingWindowOutSize(in.height, kernel, stride, padding, 1, out.height) &&
               slidingWindowOutSize(in.width, kernel, stride, padding, 1, out.width);
    }

    inline ShapeResult notFeatureMap(const std::string &layerName, const PortShape &actual)
    {
        return ShapeResult::failure(layerName + " の入力は特徴マップである必要があります(実際: " +
                                    toString(actual) + ")");
    }

    inline ShapeResult emptyOutput(const std::string &layerName, const FeatureMapShape &in)
    {
        return ShapeResult::failure(layerName + " の出力サイズが 1 未満になります(入力: " + toString(in) + ")");
    }
}

// Conv2D: in_channels == C。出力は (out_channels, 出力 H, 出力 W)。
inline ShapeResult inferOutputShapes(const Conv2DSpec &p, const std::vector<PortShape> &inputs)
{
    const auto *in = std::get_if<FeatureMapShape>(&inputs.at(0));
    if (!in)
    {
        return shape_rules_detail::notFeatureMap("Conv2D", inputs.at(0));
    }
    if (in->channels != p.inChannels)
    {
        return ShapeResult::failure("Conv2D の in_channels(" + std::to_string(p.inChannels) +
                                    ")が、入力のチャンネル数(" + std::to_string(in->channels) + ")と一致しません");
    }

    FeatureMapShape out;
    out.channels = p.outChannels;
    if (!shape_rules_detail::slidingWindowOutSize(in->height, p.kernelSize, p.stride, p.padding, p.dilation, out.height) ||
        !shape_rules_detail::slidingWindowOutSize(in->width, p.kernelSize, p.stride, p.padding, p.dilation, out.width))
    {
        return shape_rules_detail::emptyOutput("Conv2D", *in);
    }
    return ShapeResult::success({PortShape{out}});
}

// Pooling: チャンネル数は変わらず、H と W が縮む。
inline ShapeResult inferOutputShapes(const PoolingSpec &p, const std::vector<PortShape> &inputs)
{
    const auto *in = std::get_if<FeatureMapShape>(&inputs.at(0));
    if (!in)
    {
        return shape_rules_detail::notFeatureMap("Pooling", inputs.at(0));
    }

    FeatureMapShape out;
    if (!shape_rules_detail::pooledShape(*in, p.kernelSize, p.stride, p.padding, out))
    {
        return shape_rules_detail::emptyOutput("Pooling", *in);
    }
    return ShapeResult::success({PortShape{out}});
}

// IndexedPooling: 出力 y と indices は、どちらも縮んだ後の形状。
inline ShapeResult inferOutputShapes(const IndexedPoolingSpec &p, const std::vector<PortShape> &inputs)
{
    const auto *in = std::get_if<FeatureMapShape>(&inputs.at(0));
    if (!in)
    {
        return shape_rules_detail::notFeatureMap("IndexedPooling", inputs.at(0));
    }

    FeatureMapShape out;
    if (!shape_rules_detail::pooledShape(*in, p.kernelSize, p.stride, p.padding, out))
    {
        return shape_rules_detail::emptyOutput("IndexedPooling", *in);
    }
    return ShapeResult::success({PortShape{out}, PortShape{out}}); // y, indices
}

// Unpooling: x と indices の形状が一致すること。出力 H, W は (in - 1) * stride - 2 * padding + kernel。
inline ShapeResult inferOutputShapes(const UnpoolingSpec &p, const std::vector<PortShape> &inputs)
{
    const auto *x = std::get_if<FeatureMapShape>(&inputs.at(0));
    if (!x)
    {
        return shape_rules_detail::notFeatureMap("Unpooling", inputs.at(0));
    }
    const auto *indices = std::get_if<FeatureMapShape>(&inputs.at(1));
    if (!indices)
    {
        return shape_rules_detail::notFeatureMap("Unpooling(indices)", inputs.at(1));
    }
    if (!(*x == *indices))
    {
        return ShapeResult::failure("Unpooling の x(" + toString(*x) + ")と indices(" + toString(*indices) +
                                    ")の形状が一致しません");
    }

    FeatureMapShape out;
    out.channels = x->channels;
    out.height = (x->height - 1) * p.stride - 2 * p.padding + p.kernelSize;
    out.width = (x->width - 1) * p.stride - 2 * p.padding + p.kernelSize;
    if (out.height < 1 || out.width < 1)
    {
        return shape_rules_detail::emptyOutput("Unpooling", *x);
    }
    return ShapeResult::success({PortShape{out}});
}

// Upsample: xとinputsの形状が一致すること. upsampleに入って来る要素は1つ。
inline ShapeResult inferOutputShapes(const UpsampleSpec &p, const std::vector<PortShape> &inputs)
{
    const auto *x = std::get_if<FeatureMapShape>(&inputs.at(0));
    if (!x)
    {
        return shape_rules_detail::notFeatureMap("Upsample", inputs.at(0));
    }

    if (p.scaleFactor < 1)
    {
        return ShapeResult::failure("Upsampleのscale_factor(" + std::to_string(p.scaleFactor) + ")は1以上にしてください。");
    }

    FeatureMapShape out;
    out.channels = x->channels;
    // 縦横に倍率をかける。
    out.height = x->height * p.scaleFactor;
    out.width = x->width * p.scaleFactor;
    return ShapeResult::success({PortShape{out}});
}

// Add: inputsの要素は2つ以上。すべて同じ種類(特徴マップどうし、またはトークン列どうし)で、同じ形であること。
// トークン列どうしの Add は、Transformer の残差接続(x + Attention(x))に使う。
inline ShapeResult inferOutputShapes(const AddSpec &, const std::vector<PortShape> &inputs)
{
    const PortShape &first = inputs.at(0);
    for (std::size_t i = 1; i < inputs.size(); ++i)
    {
        const PortShape &other = inputs.at(i);
        const bool same = std::visit(
            [&other](const auto &a)
            {
                using T = std::decay_t<decltype(a)>;
                const auto *b = std::get_if<T>(&other);
                return b != nullptr && a == *b;
            },
            first);
        if (!same)
        {
            return ShapeResult::failure("Add の入力の形が一致しません(入力0: " + toString(first) +
                                        ", 入力" + std::to_string(i) + ": " + toString(other) + ")");
        }
    }
    return ShapeResult::success({first});
}

// Concat: inputsの要素は2つ以上。チャンネル方向に結合するので、HとWはすべて同じであること。
// 出力のチャンネル数は入力のチャンネル数の合計になる。
inline ShapeResult inferOutputShapes(const ConcatSpec &, const std::vector<PortShape> &inputs)
{
    const auto *x = std::get_if<FeatureMapShape>(&inputs.at(0));
    if (!x)
    {
        return shape_rules_detail::notFeatureMap("Concat", inputs.at(0));
    }
    FeatureMapShape out = *x;
    for (std::size_t i = 1; i < inputs.size(); ++i)
    {
        const auto *y = std::get_if<FeatureMapShape>(&inputs.at(i));
        if (!y)
        {
            return shape_rules_detail::notFeatureMap("Concat", inputs.at(i));
        }
        if (x->height != y->height || x->width != y->width)
        {
            return ShapeResult::failure("Concat の入力の H/W が一致しません(入力0: " + toString(*x) +
                                        ", 入力" + std::to_string(i) + ": " + toString(*y) + ")");
        }
        out.channels += y->channels;
    }
    return ShapeResult::success({PortShape{out}});
}

// BatchNorm: num_features == C。形状は変わらない。
inline ShapeResult inferOutputShapes(const BatchNormSpec &p, const std::vector<PortShape> &inputs)
{
    const auto *in = std::get_if<FeatureMapShape>(&inputs.at(0));
    if (!in)
    {
        return shape_rules_detail::notFeatureMap("BatchNorm", inputs.at(0));
    }
    if (in->channels != p.numFeatures)
    {
        return ShapeResult::failure("BatchNorm の num_features(" + std::to_string(p.numFeatures) +
                                    ")が、入力のチャンネル数(" + std::to_string(in->channels) + ")と一致しません");
    }
    return ShapeResult::success({inputs.at(0)});
}

// Linear: 入力の最後の次元(特徴マップなら W、トークン列なら D)に作用する(PyTorch と同じ)。
// 最後の次元 == in_features で、出力ではその次元が out_features になる。
inline ShapeResult inferOutputShapes(const LinearSpec &p, const std::vector<PortShape> &inputs)
{
    if (const auto *map = std::get_if<FeatureMapShape>(&inputs.at(0)))
    {
        if (map->width != p.inFeatures)
        {
            return ShapeResult::failure("Linear の in_features(" + std::to_string(p.inFeatures) +
                                        ")が、入力の最後の次元 W(" + std::to_string(map->width) + ")と一致しません");
        }
        FeatureMapShape out = *map;
        out.width = p.outFeatures;
        return ShapeResult::success({PortShape{out}});
    }

    const auto &tokens = std::get<TokenSequenceShape>(inputs.at(0));
    if (tokens.embeddingDim != p.inFeatures)
    {
        return ShapeResult::failure("Linear の in_features(" + std::to_string(p.inFeatures) +
                                    ")が、入力の最後の次元 D(" + std::to_string(tokens.embeddingDim) + ")と一致しません");
    }
    TokenSequenceShape out = tokens;
    out.embeddingDim = p.outFeatures;
    return ShapeResult::success({PortShape{out}});
}

// Activation: 形状は変わらない(種類は Any なので、入力の種類を引き継ぐ)。
inline ShapeResult inferOutputShapes(const ActivationSpec &, const std::vector<PortShape> &inputs)
{
    return ShapeResult::success({inputs.at(0)});
}

// ---- Self-Attention / Transformer ----

namespace shape_rules_detail
{
    inline ShapeResult notTokens(const std::string &layerName, const PortShape &actual)
    {
        return ShapeResult::failure(layerName + " の入力はトークン列である必要があります(実際: " +
                                    toString(actual) + ")");
    }

    // 埋め込みの次元の一致を確かめる。一致しなければ失敗の理由、一致すれば空文字を返す。
    inline std::string embedDimMismatch(const std::string &layerName, const std::string &portName,
                                        int64_t declared, const TokenSequenceShape &actual)
    {
        if (declared == actual.embeddingDim)
        {
            return {};
        }
        return layerName + " の embed_dim(" + std::to_string(declared) + ")が、" + portName +
               " の埋め込みの次元 D(" + std::to_string(actual.embeddingDim) + ")と一致しません";
    }

    // multi-head attention では、embed_dim をヘッドの数で等分する。
    inline std::string headsNotDivisible(const std::string &layerName, int64_t embedDim, int64_t numHeads)
    {
        if (numHeads >= 1 && embedDim % numHeads == 0)
        {
            return {};
        }
        return layerName + " の embed_dim(" + std::to_string(embedDim) + ")が num_heads(" +
               std::to_string(numHeads) + ")で割り切れません";
    }
}

// PatchEmbedding: 特徴マップ (C, H, W) → トークン列 (L = (H/p)(W/p), D = embed_dim)。
// C == in_channels。H と W は patch_size で割り切れること(端を捨てると格子に戻せなくなるため)。
inline ShapeResult inferOutputShapes(const PatchEmbeddingSpec &p, const std::vector<PortShape> &inputs)
{
    const auto *in = std::get_if<FeatureMapShape>(&inputs.at(0));
    if (!in)
    {
        return shape_rules_detail::notFeatureMap("PatchEmbedding", inputs.at(0));
    }
    if (in->channels != p.inChannels)
    {
        return ShapeResult::failure("PatchEmbedding の in_channels(" + std::to_string(p.inChannels) +
                                    ")が、入力のチャンネル数(" + std::to_string(in->channels) + ")と一致しません");
    }
    if (p.patchSize < 1 || in->height % p.patchSize != 0 || in->width % p.patchSize != 0)
    {
        return ShapeResult::failure("PatchEmbedding の patch_size(" + std::to_string(p.patchSize) +
                                    ")で、入力の H / W(" + std::to_string(in->height) + " x " +
                                    std::to_string(in->width) + ")が割り切れません");
    }

    TokenSequenceShape out;
    out.length = (in->height / p.patchSize) * (in->width / p.patchSize);
    out.embeddingDim = p.embedDim;
    return ShapeResult::success({PortShape{out}});
}

// TokensToFeatureMap: トークン列 (L, D) → 特徴マップ (D, height, width)。height × width == L。
inline ShapeResult inferOutputShapes(const TokensToFeatureMapSpec &p, const std::vector<PortShape> &inputs)
{
    const auto *in = std::get_if<TokenSequenceShape>(&inputs.at(0));
    if (!in)
    {
        return shape_rules_detail::notTokens("TokensToFeatureMap", inputs.at(0));
    }
    if (p.height < 1 || p.width < 1 || p.height * p.width != in->length)
    {
        return ShapeResult::failure("TokensToFeatureMap の height × width(" + std::to_string(p.height) + " x " +
                                    std::to_string(p.width) + ")が、入力のトークン数 L(" +
                                    std::to_string(in->length) + ")と一致しません");
    }

    FeatureMapShape out;
    out.channels = in->embeddingDim;
    out.height = p.height;
    out.width = p.width;
    return ShapeResult::success({PortShape{out}});
}

// PositionalEncoding: 形は変わらない。D == embed_dim。Learned なら L == num_tokens も必要(パラメータの形が決まっているため)。
inline ShapeResult inferOutputShapes(const PositionalEncodingSpec &p, const std::vector<PortShape> &inputs)
{
    const auto *in = std::get_if<TokenSequenceShape>(&inputs.at(0));
    if (!in)
    {
        return shape_rules_detail::notTokens("PositionalEncoding", inputs.at(0));
    }
    const std::string dimError = shape_rules_detail::embedDimMismatch("PositionalEncoding", "入力", p.embedDim, *in);
    if (!dimError.empty())
    {
        return ShapeResult::failure(dimError);
    }
    if (p.encodingType == PositionalEncodingType::Learned && in->length != p.numTokens)
    {
        return ShapeResult::failure("PositionalEncoding の num_tokens(" + std::to_string(p.numTokens) +
                                    ")が、入力のトークン数 L(" + std::to_string(in->length) + ")と一致しません");
    }
    return ShapeResult::success({inputs.at(0)});
}

// LayerNorm: 形は変わらない。トークン列なら D、特徴マップなら C が num_features と一致すること。
inline ShapeResult inferOutputShapes(const LayerNormSpec &p, const std::vector<PortShape> &inputs)
{
    if (const auto *map = std::get_if<FeatureMapShape>(&inputs.at(0)))
    {
        if (map->channels != p.numFeatures)
        {
            return ShapeResult::failure("LayerNorm の num_features(" + std::to_string(p.numFeatures) +
                                        ")が、入力のチャンネル数 C(" + std::to_string(map->channels) + ")と一致しません");
        }
        return ShapeResult::success({inputs.at(0)});
    }

    const auto &tokens = std::get<TokenSequenceShape>(inputs.at(0));
    if (tokens.embeddingDim != p.numFeatures)
    {
        return ShapeResult::failure("LayerNorm の num_features(" + std::to_string(p.numFeatures) +
                                    ")が、入力の埋め込みの次元 D(" + std::to_string(tokens.embeddingDim) + ")と一致しません");
    }
    return ShapeResult::success({inputs.at(0)});
}

// SelfAttention: 形は変わらない。D == embed_dim、embed_dim は num_heads で割り切れること。
inline ShapeResult inferOutputShapes(const SelfAttentionSpec &p, const std::vector<PortShape> &inputs)
{
    const auto *in = std::get_if<TokenSequenceShape>(&inputs.at(0));
    if (!in)
    {
        return shape_rules_detail::notTokens("SelfAttention", inputs.at(0));
    }
    for (const std::string &error : {shape_rules_detail::headsNotDivisible("SelfAttention", p.embedDim, p.numHeads),
                                     shape_rules_detail::embedDimMismatch("SelfAttention", "入力", p.embedDim, *in)})
    {
        if (!error.empty())
        {
            return ShapeResult::failure(error);
        }
    }
    return ShapeResult::success({inputs.at(0)});
}

// MultiHeadAttention: query (Lq, D), key (Lk, D), value (Lk, D) → y (Lq, D)。
// 3 つとも D == embed_dim。key と value のトークン数は一致すること(key ごとに value を 1 つ取り出すため)。
inline ShapeResult inferOutputShapes(const MultiHeadAttentionSpec &p, const std::vector<PortShape> &inputs)
{
    const char *names[] = {"query", "key", "value"};
    const TokenSequenceShape *shapes[3] = {};
    for (std::size_t i = 0; i < 3; ++i)
    {
        shapes[i] = std::get_if<TokenSequenceShape>(&inputs.at(i));
        if (!shapes[i])
        {
            return shape_rules_detail::notTokens(std::string("MultiHeadAttention(") + names[i] + ")", inputs.at(i));
        }
    }

    const std::string headsError = shape_rules_detail::headsNotDivisible("MultiHeadAttention", p.embedDim, p.numHeads);
    if (!headsError.empty())
    {
        return ShapeResult::failure(headsError);
    }
    for (std::size_t i = 0; i < 3; ++i)
    {
        const std::string error = shape_rules_detail::embedDimMismatch("MultiHeadAttention", names[i], p.embedDim, *shapes[i]);
        if (!error.empty())
        {
            return ShapeResult::failure(error);
        }
    }
    if (shapes[1]->length != shapes[2]->length)
    {
        return ShapeResult::failure("MultiHeadAttention の key(L=" + std::to_string(shapes[1]->length) +
                                    ")と value(L=" + std::to_string(shapes[2]->length) + ")のトークン数が一致しません");
    }
    return ShapeResult::success({PortShape{*shapes[0]}});
}

// TransformerEncoderLayer: 形は変わらない。D == embed_dim、embed_dim は num_heads で割り切れること。
// 活性化関数は ReLU か GELU(FFN の中で使う)。
inline ShapeResult inferOutputShapes(const TransformerEncoderLayerSpec &p, const std::vector<PortShape> &inputs)
{
    const auto *in = std::get_if<TokenSequenceShape>(&inputs.at(0));
    if (!in)
    {
        return shape_rules_detail::notTokens("TransformerEncoderLayer", inputs.at(0));
    }
    if (p.activationType != ActivationType::ReLU && p.activationType != ActivationType::GELU)
    {
        return ShapeResult::failure("TransformerEncoderLayer の活性化関数は ReLU か GELU にしてください");
    }
    for (const std::string &error : {shape_rules_detail::headsNotDivisible("TransformerEncoderLayer", p.embedDim, p.numHeads),
                                     shape_rules_detail::embedDimMismatch("TransformerEncoderLayer", "入力", p.embedDim, *in)})
    {
        if (!error.empty())
        {
            return ShapeResult::failure(error);
        }
    }
    return ShapeResult::success({inputs.at(0)});
}

// ---- NodeSpec(variant)から引く入口 ----
//
// 入っている層の種類に合う inferOutputShapes が呼ばれる。
// NodeSpec に型を足したのに上の規則を書き忘れると、ここでコンパイルエラーになる。
// 下の delete は、その「書き忘れ」をコンパイルエラーにするためのもの。これがないと、規則のない型が
// NodeSpec へ暗黙に変換されて、この関数自身を呼び続けてしまう。
template <class Spec>
ShapeResult inferOutputShapes(const Spec &, const std::vector<PortShape> &) = delete;

inline ShapeResult inferOutputShapes(const NodeSpec &spec, const std::vector<PortShape> &inputs)
{
    return std::visit([&inputs](const auto &s)
                      { return inferOutputShapes(s, inputs); },
                      spec);
}
