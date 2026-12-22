// Self-Attention / Transformer の層のテスト。
//   - 層ごと: forward の出力の形が形状推論の結果と一致する。値の並び・正規化の向きなど
//   - 形状推論: 合わない入力をエラーにする
//   - CNN + Transformer のグラフ: 1 ステップ学習で Attention の重みが変わり、checkpoint から同じ出力を再現できる

#include "training/adapters/interfaces/IModel.hpp"
#include "training/adapters/interfaces/IOptimizer.hpp"
#include "training/entities/domain_objects/CheckpointMeta.hpp"
#include "training/entities/domain_objects/OptimizerConfig.hpp"
#include "training/entities/domain_objects/model_graph/ModelGraphFingerprint.hpp"
#include "training/entities/domain_objects/model_graph/NodeShapeRules.hpp"
#include "training/entities/domain_objects/model_graph/dag/GraphShapeInference.hpp"
#include "training/entities/domain_objects/model_graph/dag/GraphValidation.hpp"
#include "training/entities/domain_objects/model_graph/dag/ModelGraphBuilder.hpp"
#include "training/infrastructure/torch_func/CrossEntropy.hpp"
#include "training/infrastructure/torch_func/TorchActivationLayer.hpp"
#include "training/infrastructure/torch_func/TorchLayerNormLayer.hpp"
#include "training/infrastructure/torch_func/TorchMultiHeadAttentionLayer.hpp"
#include "training/infrastructure/torch_func/TorchOptimizerFactory.hpp"
#include "training/infrastructure/torch_func/TorchPatchEmbeddingLayer.hpp"
#include "training/infrastructure/torch_func/TorchPositionalEncodingLayer.hpp"
#include "training/infrastructure/torch_func/TorchSelfAttentionLayer.hpp"
#include "training/infrastructure/torch_func/TorchTokensToFeatureMapLayer.hpp"
#include "training/infrastructure/torch_func/TorchTransformerEncoderLayer.hpp"
#include "training/infrastructure/torch_model/CheckpointModelLoader.hpp"
#include "training/infrastructure/torch_model/TorchModelFactory.hpp"
#include "checkpoint/infrastructure/torch/CheckpointStore.hpp"

#include <torch/torch.h>

#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#ifndef ATTENTION_LAYERS_TEST_DIR
#define ATTENTION_LAYERS_TEST_DIR "attention_layers_tmp"
#endif

using checkpoint::infrastructure::libtorch::CheckpointStore;

namespace
{
    const ComputeDevice kCpu{ComputeDeviceType::Cpu, 0};
    constexpr int64_t kBatch = 2;
    int failureCount = 0;

    void check(bool condition, const std::string &message)
    {
        std::cout << (condition ? "[PASS] " : "[FAIL] ") << message << std::endl;
        if (!condition)
        {
            ++failureCount;
        }
    }

    // 形状推論の結果(出力 1 つ)を取り出す。失敗なら理由を表示して nullptr。
    const PortShape *singleOutput(const ShapeResult &result)
    {
        if (!result.ok() || result.outputs.size() != 1)
        {
            std::cout << "    error: " << result.error << std::endl;
            return nullptr;
        }
        return &result.outputs[0];
    }

    bool tensorMatches(const PortShape &expected, const at::Tensor &actual)
    {
        if (const auto *map = std::get_if<FeatureMapShape>(&expected))
        {
            return actual.dim() == 4 && actual.size(0) == kBatch && actual.size(1) == map->channels &&
                   actual.size(2) == map->height && actual.size(3) == map->width;
        }
        const auto &tokens = std::get<TokenSequenceShape>(expected);
        return actual.dim() == 3 && actual.size(0) == kBatch && actual.size(1) == tokens.length &&
               actual.size(2) == tokens.embeddingDim;
    }

    at::Tensor randomOf(const PortShape &shape)
    {
        if (const auto *map = std::get_if<FeatureMapShape>(&shape))
        {
            return torch::randn({kBatch, map->channels, map->height, map->width});
        }
        const auto &tokens = std::get<TokenSequenceShape>(shape);
        return torch::randn({kBatch, tokens.length, tokens.embeddingDim});
    }

    // 形状推論の結果と、実際の forward の出力の形が一致することを確かめる。
    template <class Spec>
    void checkForwardMatchesShapeRule(const Spec &spec, ILayer &layer, const std::vector<PortShape> &inputs,
                                      const std::string &name)
    {
        const ShapeResult inferred = inferOutputShapes(spec, inputs); // expected はこの中を指すので、先に変数に置く
        const PortShape *expected = singleOutput(inferred);
        check(expected != nullptr, name + ": 形状推論が通る");
        if (expected == nullptr)
        {
            return;
        }
        std::vector<at::Tensor> tensors;
        for (const PortShape &shape : inputs)
        {
            tensors.push_back(randomOf(shape));
        }
        layer.setTrain(false);
        const std::vector<at::Tensor> outputs = layer.forward(tensors);
        check(outputs.size() == 1 && tensorMatches(*expected, outputs[0]),
              name + ": forward の出力の形が、形状推論の結果 " + toString(*expected) + " と一致する");
    }

    void checkShapeError(const ShapeResult &result, const std::string &name)
    {
        check(!result.ok(), name + " をエラーにする");
        if (!result.ok())
        {
            std::cout << "    error: " << result.error << std::endl;
        }
    }

    // ---- 層ごと ----

    void testPatchEmbeddingAndBack()
    {
        PatchEmbeddingSpec patch{3, 8, 4};
        TorchPatchEmbeddingLayer patchLayer(patch);
        checkForwardMatchesShapeRule(patch, patchLayer, {FeatureMapShape{3, 16, 8}}, "PatchEmbedding(p=4, 16x8)");

        TokensToFeatureMapSpec toMap{4, 2};
        TorchTokensToFeatureMapLayer toMapLayer(toMap);
        checkForwardMatchesShapeRule(toMap, toMapLayer, {TokenSequenceShape{8, 8}}, "TokensToFeatureMap(4x2)");

        // patch_size = 1 で埋め込みを恒等写像にすると、トークン [n, h*W + w, c] = 入力 [n, c, h, w](行優先)になる。
        PatchEmbeddingSpec identitySpec{3, 3, 1};
        TorchPatchEmbeddingLayer identity(identitySpec);
        {
            torch::NoGradGuard noGrad;
            const std::vector<at::Tensor> params = identity.parameters(); // weight (3, 3, 1, 1), bias (3)
            params[0].copy_(torch::eye(3).view({3, 3, 1, 1}));
            params[1].zero_();
        }
        const at::Tensor image = torch::randn({kBatch, 3, 4, 5});
        const at::Tensor tokens = identity.forward({image})[0];
        check(torch::allclose(tokens[1][2 * 5 + 3], image.index({1, torch::indexing::Slice(), 2, 3})),
              "PatchEmbedding のトークンは行優先に並ぶ(トークン 2*W+3 = 画素 (2, 3))");

        const at::Tensor back = TorchTokensToFeatureMapLayer(TokensToFeatureMapSpec{4, 5}).forward({tokens})[0];
        check(torch::allclose(back, image), "PatchEmbedding(恒等)→ TokensToFeatureMap で元の特徴マップに戻る");
    }

    void testPositionalEncoding()
    {
        PositionalEncodingSpec learned{PositionalEncodingType::Learned, 6, 8};
        TorchPositionalEncodingLayer learnedLayer(learned);
        checkForwardMatchesShapeRule(learned, learnedLayer, {TokenSequenceShape{6, 8}}, "PositionalEncoding(learned)");
        const std::vector<at::Tensor> learnedParams = learnedLayer.parameters();
        check(learnedParams.size() == 1 && learnedParams[0].sizes() == at::IntArrayRef({1, 6, 8}) &&
                  learnedParams[0].requires_grad(),
              "learned は学習するパラメータ (1, L, D) を 1 つ持つ");

        PositionalEncodingSpec sinusoidal{PositionalEncodingType::Sinusoidal, 1, 7};
        TorchPositionalEncodingLayer sinusoidalLayer(sinusoidal);
        // sinusoidal は num_tokens を使わない(L = 5 でも通る)。D = 7(奇数)でも作れる
        checkForwardMatchesShapeRule(sinusoidal, sinusoidalLayer, {TokenSequenceShape{5, 7}}, "PositionalEncoding(sinusoidal, D 奇数)");
        check(sinusoidalLayer.parameters().empty(), "sinusoidal はパラメータを持たない(checkpoint に何も足さない)");

        const at::Tensor zeros = torch::zeros({1, 3, 4});
        const at::Tensor pe = TorchPositionalEncodingLayer(PositionalEncodingSpec{PositionalEncodingType::Sinusoidal, 1, 4})
                                  .forward({zeros})[0][0]; // (L, D)
        // pos 0: sin(0) = 0, cos(0) = 1。pos 1, i = 0: sin(1), cos(1)
        const at::Tensor expected0 = torch::tensor({0.0f, 1.0f, 0.0f, 1.0f});
        check(torch::allclose(pe[0], expected0, 1e-6, 1e-6), "sinusoidal の位置 0 は [sin 0, cos 0, ...] = [0, 1, 0, 1]");
        check(std::fabs(pe[1][0].item<float>() - std::sin(1.0f)) < 1e-6 &&
                  std::fabs(pe[1][1].item<float>() - std::cos(1.0f)) < 1e-6,
              "sinusoidal の位置 1 の先頭 2 つは sin(1), cos(1)");
    }

    void testLayerNorm()
    {
        LayerNormSpec spec{6, 1e-5};
        TorchLayerNormLayer tokensLayer(spec);
        checkForwardMatchesShapeRule(spec, tokensLayer, {TokenSequenceShape{5, 6}}, "LayerNorm(トークン列)");
        TorchLayerNormLayer mapLayer(spec);
        checkForwardMatchesShapeRule(spec, mapLayer, {FeatureMapShape{6, 3, 4}}, "LayerNorm(特徴マップ)");

        // 特徴マップでは画素ごとに C 方向で正規化する(初期値はスケール 1、シフト 0)。
        const at::Tensor y = mapLayer.forward({torch::randn({kBatch, 6, 3, 4}) * 5 + 3})[0];
        check(torch::allclose(y.mean(1), torch::zeros({kBatch, 3, 4}), 1e-4, 1e-4),
              "LayerNorm(特徴マップ)は画素ごとの C 方向の平均が 0 になる");
    }

    void testAttention()
    {
        SelfAttentionSpec selfSpec{8, 2, 0.0, true};
        TorchSelfAttentionLayer selfLayer(selfSpec);
        checkForwardMatchesShapeRule(selfSpec, selfLayer, {TokenSequenceShape{5, 8}}, "SelfAttention");

        MultiHeadAttentionSpec crossSpec{8, 4, 0.0, true};
        TorchMultiHeadAttentionLayer crossLayer(crossSpec);
        checkForwardMatchesShapeRule(crossSpec, crossLayer,
                                     {TokenSequenceShape{3, 8}, TokenSequenceShape{7, 8}, TokenSequenceShape{7, 8}},
                                     "MultiHeadAttention(Lq=3, Lk=7)");

        // 同じ重みなら、MultiHeadAttention の 3 ポートに同じ入力を入れると SelfAttention と一致する。
        TorchMultiHeadAttentionLayer sameAsSelf(MultiHeadAttentionSpec{8, 2, 0.0, true});
        {
            torch::NoGradGuard noGrad;
            const std::vector<at::Tensor> from = selfLayer.parameters();
            const std::vector<at::Tensor> to = sameAsSelf.parameters();
            for (std::size_t i = 0; i < from.size(); ++i)
            {
                to[i].copy_(from[i]);
            }
        }
        const at::Tensor x = torch::randn({kBatch, 5, 8});
        check(torch::allclose(selfLayer.forward({x})[0], sameAsSelf.forward({x, x, x})[0], 1e-5, 1e-6),
              "MultiHeadAttention(query = key = value)は SelfAttention と一致する");

        // バッチの各サンプルは独立に処理される((N, L, D) と (L, N, D) の転置を取り違えていないこと)。
        const at::Tensor single = selfLayer.forward({x.index({torch::indexing::Slice(1, 2)})})[0];
        check(torch::allclose(selfLayer.forward({x})[0].index({torch::indexing::Slice(1, 2)}), single, 1e-5, 1e-6),
              "SelfAttention はサンプルごとに独立(バッチの次元を取り違えていない)");
    }

    void testTransformerEncoderLayer()
    {
        for (const bool normFirst : {true, false})
        {
            const std::string name = std::string("TransformerEncoderLayer(") + (normFirst ? "pre-norm" : "post-norm") + ")";
            TransformerEncoderLayerSpec spec{16, 4, 32, 0.1, ActivationType::GELU, normFirst};
            TorchTransformerEncoderLayer layer(spec);
            checkForwardMatchesShapeRule(spec, layer, {TokenSequenceShape{9, 16}}, name);

            // MultiheadAttention 4 つ(in_proj の w/b、out_proj の w/b)+ Linear 2 つ(w/b)+ LayerNorm 2 つ(w/b)= 12
            check(layer.parameters().size() == 12, name + ": パラメータは 12 個");

            const at::Tensor x = torch::randn({kBatch, 9, 16});
            layer.setTrain(false);
            check(torch::equal(layer.forward({x})[0], layer.forward({x})[0]), name + ": eval では dropout がかからない(同じ出力)");
            layer.setTrain(true);
            check(!torch::equal(layer.forward({x})[0], layer.forward({x})[0]), name + ": train では dropout がかかる");

            if (!normFirst)
            {
                layer.setTrain(false);
                const at::Tensor y = layer.forward({x})[0];
                check(torch::allclose(y.mean(-1), torch::zeros({kBatch, 9}), 1e-4, 1e-4),
                      name + ": 最後が LayerNorm なので、トークンごとの平均が 0");
            }
        }
    }

    void testGelu()
    {
        ActivationSpec spec;
        spec.activationType = ActivationType::GELU;
        const at::Tensor x = torch::tensor({-1.0f, 0.0f, 1.0f});
        check(torch::allclose(TorchActivationLayer(spec).forward({x})[0], torch::gelu(x)), "Activation(GELU)は torch::gelu と一致する");
    }

    // ---- 形状推論のエラー ----

    void testShapeErrors()
    {
        checkShapeError(inferOutputShapes(PatchEmbeddingSpec{3, 8, 3}, {FeatureMapShape{3, 16, 16}}), "PatchEmbedding: H/W が patch_size で割り切れない");
        checkShapeError(inferOutputShapes(PatchEmbeddingSpec{4, 8, 4}, {FeatureMapShape{3, 16, 16}}), "PatchEmbedding: in_channels の不一致");
        checkShapeError(inferOutputShapes(PatchEmbeddingSpec{3, 8, 4}, {TokenSequenceShape{16, 3}}), "PatchEmbedding: トークン列の入力");
        checkShapeError(inferOutputShapes(TokensToFeatureMapSpec{4, 3}, {TokenSequenceShape{16, 8}}), "TokensToFeatureMap: height × width ≠ L");
        checkShapeError(inferOutputShapes(PositionalEncodingSpec{PositionalEncodingType::Learned, 10, 8}, {TokenSequenceShape{16, 8}}),
                        "PositionalEncoding(learned): num_tokens ≠ L");
        checkShapeError(inferOutputShapes(PositionalEncodingSpec{PositionalEncodingType::Sinusoidal, 16, 6}, {TokenSequenceShape{16, 8}}),
                        "PositionalEncoding: embed_dim ≠ D");
        checkShapeError(inferOutputShapes(LayerNormSpec{6, 1e-5}, {TokenSequenceShape{16, 8}}), "LayerNorm: num_features ≠ D");
        checkShapeError(inferOutputShapes(SelfAttentionSpec{8, 3, 0.0, true}, {TokenSequenceShape{16, 8}}), "SelfAttention: embed_dim が num_heads で割り切れない");
        checkShapeError(inferOutputShapes(SelfAttentionSpec{8, 2, 0.0, true}, {FeatureMapShape{8, 4, 4}}), "SelfAttention: 特徴マップの入力");
        checkShapeError(inferOutputShapes(MultiHeadAttentionSpec{8, 2, 0.0, true},
                                          {TokenSequenceShape{3, 8}, TokenSequenceShape{7, 8}, TokenSequenceShape{6, 8}}),
                        "MultiHeadAttention: key と value のトークン数の不一致");
        checkShapeError(inferOutputShapes(MultiHeadAttentionSpec{8, 2, 0.0, true},
                                          {TokenSequenceShape{3, 8}, TokenSequenceShape{7, 4}, TokenSequenceShape{7, 8}}),
                        "MultiHeadAttention: key の D ≠ embed_dim");
        checkShapeError(inferOutputShapes(TransformerEncoderLayerSpec{8, 2, 16, 0.1, ActivationType::Tanh, true}, {TokenSequenceShape{4, 8}}),
                        "TransformerEncoderLayer: ReLU / GELU 以外の活性化関数");

        const ShapeResult tokensAdd = inferOutputShapes(AddSpec{}, {TokenSequenceShape{16, 8}, TokenSequenceShape{16, 8}});
        const PortShape *added = singleOutput(tokensAdd);
        check(added != nullptr && std::holds_alternative<TokenSequenceShape>(*added), "Add: トークン列どうしを足せる(残差接続)");
        checkShapeError(inferOutputShapes(AddSpec{}, {TokenSequenceShape{16, 8}, FeatureMapShape{8, 4, 4}}), "Add: トークン列と特徴マップの混在");
        checkShapeError(inferOutputShapes(AddSpec{}, {TokenSequenceShape{16, 8}, TokenSequenceShape{16, 4}}), "Add: トークン列の形の不一致");
    }

    // ---- CNN + Transformer のグラフ ----

    // Conv → PatchEmbedding → PositionalEncoding → TransformerEncoderLayer ─┬→ Add → LayerNorm → Linear → TokensToFeatureMap → Upsample → Conv
    //                                     └──────── SelfAttention ─────────┘
    // (Linear はトークン列の D に作用する。ポートの種類が Any なので、トークン列もつなげる)
    ModelGraph makeHybridGraph(int64_t numClasses)
    {
        ModelGraphBuilder graph;

        Conv2DSpec stem;
        stem.inChannels = 3;
        stem.outChannels = 8;
        stem.kernelSize = 3;
        stem.padding = 1;
        graph.add(NodeSpec{stem});
        graph.add(NodeSpec{PatchEmbeddingSpec{8, 16, 4}});                              // (16x16) → L = 16, D = 16
        graph.add(NodeSpec{PositionalEncodingSpec{PositionalEncodingType::Learned, 16, 16}});
        const std::string encoder = graph.add(NodeSpec{TransformerEncoderLayerSpec{16, 4, 32, 0.0, ActivationType::GELU, true}});
        const std::string attention = graph.add(NodeSpec{SelfAttentionSpec{16, 2, 0.0, true}});
        graph.add(NodeSpec{AddSpec{}}, {NodeInput{"x", PortRef{encoder, "y"}}, NodeInput{"x", PortRef{attention, "y"}}});
        graph.add(NodeSpec{LayerNormSpec{16, 1e-5}});
        graph.add(NodeSpec{LinearSpec{16, 16, true}});
        graph.add(NodeSpec{TokensToFeatureMapSpec{4, 4}});
        UpsampleSpec upsample;
        upsample.upsampleMode = UpsampleMode::Bilinear;
        upsample.scaleFactor = 4;
        graph.add(NodeSpec{upsample});

        Conv2DSpec head;
        head.inChannels = 16;
        head.outChannels = numClasses;
        head.kernelSize = 1;
        graph.add(NodeSpec{head});
        return graph.build();
    }

    std::vector<at::Tensor> snapshot(const std::vector<at::Tensor> &params)
    {
        std::vector<at::Tensor> out;
        for (const auto &p : params)
        {
            out.push_back(p.detach().clone());
        }
        return out;
    }

    void testHybridGraphTrainsAndRestores()
    {
        const int64_t numClasses = 3;
        const ModelGraph graph = makeHybridGraph(numClasses);
        const ValidatedModelGraph validated = ValidatedModelGraph::create(graph);

        const std::vector<GraphValidationError> shapeErrors = validateGraphShapes(validated, FeatureMapShape{3, 16, 16}, numClasses);
        for (const auto &error : shapeErrors)
        {
            std::cout << "    error: " << error.message << std::endl;
        }
        check(shapeErrors.empty(), "CNN + Transformer のグラフが形状の検証を通る(出力 = クラス数 x 入力の H/W)");

        auto modelFactory = std::make_shared<TorchModelFactory>();
        auto optimizerFactory = std::make_shared<TorchOptimizerFactory>();
        std::shared_ptr<IModel> model = modelFactory->create(validated, kCpu, FloatPrecision::FP32);
        std::vector<at::Tensor> params = model->parameters();

        OptimizerConfig optimizerConfig;
        optimizerConfig.learningRate = 0.01;
        optimizerConfig.kind = AdamOptimizerConfig{};
        std::shared_ptr<IOptimizer> optimizer = optimizerFactory->create(params, optimizerConfig);

        at::Tensor input = torch::randn({kBatch, 3, 16, 16});
        at::Tensor target = torch::randint(0, numClasses, {kBatch, 16, 16}, torch::TensorOptions().dtype(torch::kInt64));

        const std::vector<at::Tensor> before = snapshot(params);
        model->setTrain();
        CrossEntropy loss;
        const at::Tensor lossValue = model->trainStep(input, target, loss, *optimizer);
        check(std::isfinite(lossValue.item<double>()), "1 ステップ学習の loss が有限");

        bool allChanged = true;
        for (std::size_t i = 0; i < params.size(); ++i)
        {
            if (torch::equal(before[i], params[i]))
            {
                allChanged = false;
                std::cout << "    変わらなかったパラメータ: " << i << " " << params[i].sizes() << std::endl;
            }
        }
        check(allChanged, "Attention・位置エンコーディングを含むすべての重みに勾配が届き、更新される");

        // checkpoint に保存し、.pt だけからモデルを組み直して同じ出力になること。
        const std::filesystem::path dir = ATTENTION_LAYERS_TEST_DIR;
        std::filesystem::remove_all(dir);
        std::filesystem::create_directories(dir);
        {
            CheckpointStore store(model, optimizer, dir.string(), "attention", graph);
            store.saveBest(CheckpointMeta{1, 0.5});
        }
        CheckpointModelLoader loader(modelFactory, optimizerFactory);
        RestoredCheckpoint restored = loader.load((dir / "attention_best.pt").string(), optimizerConfig, kCpu, FloatPrecision::FP32);
        check(modelGraphFingerprint(restored.graph) == modelGraphFingerprint(graph),
              "checkpoint から復元したグラフ(新しい層のパラメータを含む)が保存時と一致する");

        model->setEval();
        restored.model->setEval();
        torch::NoGradGuard noGrad;
        check(torch::allclose(model->forward(input), restored.model->forward(input), 1e-5, 1e-6),
              "checkpoint から組み直したモデルが同じ出力を返す");
        std::filesystem::remove_all(dir);
    }
}

int main()
{
    torch::manual_seed(0);

    testPatchEmbeddingAndBack();
    testPositionalEncoding();
    testLayerNorm();
    testAttention();
    testTransformerEncoderLayer();
    testGelu();
    testShapeErrors();
    testHybridGraphTrainsAndRestores();

    if (failureCount > 0)
    {
        std::cout << failureCount << " 件失敗" << std::endl;
        return 1;
    }
    std::cout << "すべて成功" << std::endl;
    return 0;
}
