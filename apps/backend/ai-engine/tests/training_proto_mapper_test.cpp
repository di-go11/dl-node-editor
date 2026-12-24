// TrainingProtoMapper(proto <-> ドメインの変換と値の確認)の単体テスト。
// torch に依存しない(ai_engine_grpc / ai_engine_proto と、グラフの検証の GraphValidation.cpp だけをリンクする)。

#include "api/grpc/TrainingProtoMapper.hpp"
#include "training/entities/domain_objects/LossClassSettings.hpp"

#include <cmath>
#include <cstddef>
#include <functional>
#include <iostream>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace
{
    int failureCount = 0;

    void check(bool condition, const std::string &message)
    {
        std::cout << (condition ? "[PASS] " : "[FAIL] ") << message << std::endl;
        if (!condition)
        {
            ++failureCount;
        }
    }

    // model_graph にノードを 1 つ足す。層は Conv2D(値はすべて正しい)。入力はつながない。
    model::v1::Node *addConvNode(training::v1::StartTrainingRequest &r, const std::string &id)
    {
        model::v1::Node *node = r.mutable_model_graph()->add_nodes();
        node->set_id(id);
        auto *conv = node->mutable_spec()->mutable_conv2d();
        conv->set_in_channels(3);
        conv->set_out_channels(3);
        conv->set_kernel_size(3);
        conv->set_stride(1);
        conv->set_padding(1);
        conv->set_dilation(1);
        return node;
    }

    // node の入力ポート port に、ノード sourceId の出力ポート sourcePort をつなぐ。
    // sourceId も sourcePort も空 = グラフ入力(画像)。
    void connect(model::v1::Node *node, const std::string &port, const std::string &sourceId, const std::string &sourcePort)
    {
        model::v1::NodeInput *input = node->add_inputs();
        input->set_port(port);
        input->mutable_source()->set_node_id(sourceId);
        input->mutable_source()->set_port(sourcePort);
    }

    void addOutput(training::v1::StartTrainingRequest &r, const std::string &nodeId, const std::string &port)
    {
        model::v1::PortRef *output = r.mutable_model_graph()->add_outputs();
        output->set_node_id(nodeId);
        output->set_port(port);
    }

    // Rust 側が送る想定の、正しいリクエスト(画像セグメンテーション、Conv 1 層)。
    // グラフ: グラフ入力 → conv1(x → y)→ モデルの出力
    // 最小のテスト・フィクスチャ
    training::v1::StartTrainingRequest makeValidRequest()
    {
        training::v1::StartTrainingRequest r;
        r.set_model_name("seg_model-1");
        r.set_model_id("0b6f3c1e-7a2d-4c11-9e55-2f7d8a9b0c13");
        connect(addConvNode(r, "conv1"), "x", "", "");
        addOutput(r, "conv1", "y");

        r.mutable_optimizer()->set_learning_rate(0.005);
        auto *adam = r.mutable_optimizer()->mutable_adam();
        adam->set_beta1(0.9);
        adam->set_beta2(0.999);
        adam->set_eps(1e-8);

        r.mutable_loss()->mutable_cross_entropy();
        r.set_epoch(3);
        r.set_batch(2);
        r.set_dataset_path("/data/train");
        r.set_device("cuda:1");
        r.set_save_last_every(2);

        auto *image = r.mutable_data_spec()->mutable_image();
        image->mutable_annotation()->mutable_pascal_voc()->set_include_difficult(true);
        image->set_input_width(128);
        image->set_input_height(96);
        image->mutable_task_specs()->mutable_segmentation()->set_ignore_index(255);
        return r;
    }

    // model_graph を「conv1, conv2(どちらもグラフ入力から)→ id → モデルの出力」に置き換え、合流するノードを返す。
    // nodes は実行順と逆に並べる(id、conv1、conv2 の順)。層の種類(add / concat)は呼び出し側で設定する。
    model::v1::Node *replaceWithMergeGraph(training::v1::StartTrainingRequest &r, const std::string &id)
    {
        r.mutable_model_graph()->Clear();
        model::v1::Node *merge = r.mutable_model_graph()->add_nodes();
        merge->set_id(id);
        connect(merge, "x", "conv1", "y");
        connect(merge, "x", "conv2", "y");
        connect(addConvNode(r, "conv1"), "x", "", "");
        connect(addConvNode(r, "conv2"), "x", "", "");
        addOutput(r, id, "y");
        return merge;
    }

    // model_graph を、CNN と Transformer を混ぜたグラフに置き換える。
    //   conv1 → patch → pos → encoder → attention(query = encoder、key / value = patch)→ norm → to_map → モデルの出力
    // 各層の値は、既定値と区別できる値にする。
    struct TransformerNodes
    {
        model::v1::Node *patch;
        model::v1::Node *pos;
        model::v1::Node *encoder;
        model::v1::Node *attention;
        model::v1::Node *norm;
        model::v1::Node *toMap;
    };

    TransformerNodes replaceWithTransformerGraph(training::v1::StartTrainingRequest &r)
    {
        r.mutable_model_graph()->Clear();
        connect(addConvNode(r, "conv1"), "x", "", "");
        model::v1::ModelGraph *graph = r.mutable_model_graph();
        TransformerNodes n{};

        n.patch = graph->add_nodes();
        n.patch->set_id("patch");
        auto *patch = n.patch->mutable_spec()->mutable_patch_embedding();
        patch->set_in_channels(3);
        patch->set_embed_dim(16);
        patch->set_patch_size(4);
        connect(n.patch, "x", "conv1", "y");

        n.pos = graph->add_nodes();
        n.pos->set_id("pos");
        auto *pos = n.pos->mutable_spec()->mutable_positional_encoding();
        pos->set_encoding_type(model::v1::POSITIONAL_ENCODING_TYPE_SINUSOIDAL);
        pos->set_num_tokens(768);
        pos->set_embed_dim(16);
        connect(n.pos, "x", "patch", "y");

        n.encoder = graph->add_nodes();
        n.encoder->set_id("encoder");
        auto *encoder = n.encoder->mutable_spec()->mutable_transformer_encoder_layer();
        encoder->set_embed_dim(16);
        encoder->set_num_heads(4);
        encoder->set_feedforward_dim(64);
        encoder->set_dropout(0.25);
        encoder->set_activation_type(model::v1::ACTIVATION_TYPE_RELU);
        encoder->set_norm_first(false);
        connect(n.encoder, "x", "pos", "y");

        n.attention = graph->add_nodes();
        n.attention->set_id("attention");
        auto *attention = n.attention->mutable_spec()->mutable_multi_head_attention();
        attention->set_embed_dim(16);
        attention->set_num_heads(2);
        attention->set_dropout(0.5);
        attention->set_bias(false);
        connect(n.attention, "query", "encoder", "y");
        connect(n.attention, "key", "patch", "y");
        connect(n.attention, "value", "patch", "y");

        n.norm = graph->add_nodes();
        n.norm->set_id("norm");
        n.norm->mutable_spec()->mutable_layer_norm()->set_num_features(16);
        n.norm->mutable_spec()->mutable_layer_norm()->set_eps(1e-6);
        connect(n.norm, "x", "attention", "y");

        n.toMap = graph->add_nodes();
        n.toMap->set_id("to_map");
        n.toMap->mutable_spec()->mutable_tokens_to_feature_map()->set_height(24);
        n.toMap->mutable_spec()->mutable_tokens_to_feature_map()->set_width(32);
        connect(n.toMap, "x", "norm", "y");

        addOutput(r, "to_map", "y");
        return n;
    }

    // modify で壊したリクエストが invalid_argument で拒否されるか。
    void checkRejected(const std::function<void(training::v1::StartTrainingRequest &)> &modify, const std::string &message)
    {
        training::v1::StartTrainingRequest r = makeValidRequest();
        modify(r);
        bool rejected = false;
        try
        {
            toStartTrainingCommand(r);
        }
        catch (const std::invalid_argument &)
        {
            rejected = true;
        }
        check(rejected, "拒否: " + message);
    }

    // modify で壊したリクエストを変換したときの、invalid_argument のメッセージ。拒否されなければ空。
    std::string rejectionMessage(const std::function<void(training::v1::StartTrainingRequest &)> &modify)
    {
        training::v1::StartTrainingRequest r = makeValidRequest();
        modify(r);
        try
        {
            toStartTrainingCommand(r);
        }
        catch (const std::invalid_argument &e)
        {
            return e.what();
        }
        return "";
    }

    bool contains(const std::string &text, const std::string &part)
    {
        return text.find(part) != std::string::npos;
    }
} // namespace

int main()
{
    // ---------- 正しいリクエストの変換 ----------
    {
        const StartTrainingCommand c = toStartTrainingCommand(makeValidRequest());
        check(c.modelId == "0b6f3c1e-7a2d-4c11-9e55-2f7d8a9b0c13", "変換: model_id(UUID をそのまま通す)");
        check(!c.resume, "変換: resume 未指定は false(最初から学習)");
        check(c.modelGraph.has_value(), "変換: model_graph は検証済みのグラフとして入る");
        if (c.modelGraph.has_value())
        {
            const ModelGraph &g = c.modelGraph->getGraph();
            check(g.nodes.size() == 1 && g.nodes[0].id == "conv1" &&
                      std::holds_alternative<Conv2DSpec>(g.nodes[0].spec) &&
                      std::get<Conv2DSpec>(g.nodes[0].spec).padding == 1,
                  "変換: model_graph のノード(ID と Conv2D)");
            check(g.nodes.size() == 1 && g.nodes[0].inputs.size() == 1 && g.nodes[0].inputs[0].port == "x" &&
                      g.nodes[0].inputs[0].source.nodeId.empty() && g.nodes[0].inputs[0].source.port.empty(),
                  "変換: model_graph の入力の接続(グラフ入力 → x)");
            check(g.outputs.size() == 1 && g.outputs[0].nodeId == "conv1" && g.outputs[0].port == "y",
                  "変換: model_graph の outputs");
        }
        check(std::holds_alternative<AdamOptimizerConfig>(c.optimizer.kind) &&
                  c.optimizer.learningRate == 0.005,
              "変換: optimizer(Adam)");
        check(std::holds_alternative<CrossEntropyConfig>(c.loss), "変換: loss(CrossEntropy)");
        check(c.epochSize == 3 && c.batchSize == 2 && c.saveLastEvery == 2, "変換: epoch / batch / save_last_every");
        check(c.datasetPath == "/data/train", "変換: dataset_path");
        check(c.device.type == ComputeDeviceType::Cuda && c.device.index == 1, "変換: device(cuda:1)");

        const ImageSpec *image = std::get_if<ImageSpec>(&c.dataSpec);
        check(image != nullptr && image->inputWidth == 128 && image->inputHeight == 96, "変換: data_spec.image の入力サイズ");
        check(image != nullptr && std::get<PascalVocConfig>(image->annotation).includeDifficult,
              "変換: data_spec.image.annotation(PascalVoc)");
        const SegmentationSpec *seg = image ? std::get_if<SegmentationSpec>(&image->taskSpecs) : nullptr;
        check(seg != nullptr && seg->ignoreIndex == 255, "変換: task_specs.segmentation.ignore_index");
        check(seg != nullptr && !seg->ignoreColor.has_value(),
              "変換: ignore_color_enabled = false なら ignoreColor は nullopt(r/g/b は読まない)");
    }
    {
        // 独自形式(labelmap.txt 付き)は OriginalConfig になる。
        training::v1::StartTrainingRequest r = makeValidRequest();
        r.mutable_data_spec()->mutable_image()->mutable_annotation()->mutable_original();
        const StartTrainingCommand c = toStartTrainingCommand(r);
        const ImageSpec *image = std::get_if<ImageSpec>(&c.dataSpec);
        check(image != nullptr && std::holds_alternative<OriginalConfig>(image->annotation),
              "変換: data_spec.image.annotation(Original)");
    }
    {
        // 無視する色を有効にすると、r/g/b が ignoreColor に入る。
        training::v1::StartTrainingRequest r = makeValidRequest();
        auto *seg = r.mutable_data_spec()->mutable_image()->mutable_task_specs()->mutable_segmentation();
        seg->set_ignore_color_enabled(true);
        seg->set_ignore_color_r(224);
        seg->set_ignore_color_g(224);
        seg->set_ignore_color_b(192);
        const StartTrainingCommand c = toStartTrainingCommand(r);
        const ImageSpec *image = std::get_if<ImageSpec>(&c.dataSpec);
        const SegmentationSpec *spec = image ? std::get_if<SegmentationSpec>(&image->taskSpecs) : nullptr;
        check(spec != nullptr && spec->ignoreColor.has_value() && spec->ignoreColor->getR() == 224 &&
                  spec->ignoreColor->getG() == 224 && spec->ignoreColor->getB() == 192,
              "変換: task_specs.segmentation.ignore_color(224,224,192)");
    }
    {
        // 無効なら、範囲外の r/g/b が入っていても読まない(拒否しない)。
        training::v1::StartTrainingRequest r = makeValidRequest();
        r.mutable_data_spec()->mutable_image()->mutable_task_specs()->mutable_segmentation()->set_ignore_color_r(999);
        const StartTrainingCommand c = toStartTrainingCommand(r);
        const ImageSpec *image = std::get_if<ImageSpec>(&c.dataSpec);
        const SegmentationSpec *spec = image ? std::get_if<SegmentationSpec>(&image->taskSpecs) : nullptr;
        check(spec != nullptr && !spec->ignoreColor.has_value(), "変換: ignore_color_enabled = false なら r/g/b を検証しない");
    }
    {
        // 分岐のある DAG: conv1 → pool →(y と indices の 2 本)→ unpool → モデルの出力。
        // nodes は実行順と逆に並べて送る(並び順のまま保持され、実行順は別に求まる)。
        training::v1::StartTrainingRequest r = makeValidRequest();
        model::v1::ModelGraph *graph = r.mutable_model_graph();
        graph->Clear();

        model::v1::Node *unpool = graph->add_nodes();
        unpool->set_id("unpool");
        unpool->mutable_spec()->mutable_unpooling()->set_kernel_size(2);
        unpool->mutable_spec()->mutable_unpooling()->set_stride(2);
        connect(unpool, "x", "pool", "y");
        connect(unpool, "indices", "pool", "indices");

        model::v1::Node *pool = graph->add_nodes();
        pool->set_id("pool");
        pool->mutable_spec()->mutable_indexed_pooling()->set_kernel_size(2);
        pool->mutable_spec()->mutable_indexed_pooling()->set_stride(2);
        connect(pool, "x", "conv1", "y");

        connect(addConvNode(r, "conv1"), "x", "", "");
        addOutput(r, "unpool", "y");

        const StartTrainingCommand c = toStartTrainingCommand(r);
        check(c.modelGraph.has_value(), "変換(DAG): 分岐のあるグラフが検証を通る");
        if (c.modelGraph.has_value())
        {
            const ModelGraph &g = c.modelGraph->getGraph();
            check(g.nodes.size() == 3 && g.nodes[0].id == "unpool" && g.nodes[1].id == "pool" && g.nodes[2].id == "conv1",
                  "変換(DAG): nodes は送った並び順のまま");
            check(g.nodes.size() == 3 && std::holds_alternative<UnpoolingSpec>(g.nodes[0].spec) &&
                      std::holds_alternative<IndexedPoolingSpec>(g.nodes[1].spec),
                  "変換(DAG): 層の種類(Unpooling / IndexedPooling)");
            check(g.nodes.size() == 3 && g.nodes[0].inputs.size() == 2 &&
                      g.nodes[0].inputs[0].port == "x" && g.nodes[0].inputs[0].source.nodeId == "pool" &&
                      g.nodes[0].inputs[0].source.port == "y" &&
                      g.nodes[0].inputs[1].port == "indices" && g.nodes[0].inputs[1].source.nodeId == "pool" &&
                      g.nodes[0].inputs[1].source.port == "indices",
                  "変換(DAG): 同じノードから 2 本の接続(y と indices)");
            check(c.modelGraph->getOrder() == std::vector<std::size_t>{2, 1, 0},
                  "変換(DAG): 実行順は conv1 → pool → unpool");
            check(g.outputs.size() == 1 && g.outputs[0].nodeId == "unpool" && g.outputs[0].port == "y",
                  "変換(DAG): outputs");
        }
    }
    {
        // 分岐のある DAG: conv1 → pool →(IndexedPooling の y だけの出力)→ Upsample → モデルの出力。
        // nodes は実行順と逆に並べて送る(並び順のまま保持され、実行順は別に求まる)。
        training::v1::StartTrainingRequest r = makeValidRequest();
        model::v1::ModelGraph *graph = r.mutable_model_graph(); // 書き込み用ポインタを生成して擬似的にグラフを作成する。
        graph->Clear();

        model::v1::Node *upsample = graph->add_nodes();
        upsample->set_id("upsample");
        // 値が渡ったことを区別できるよう、どちらも既定値(Nearest、2 倍)と違う値で送る
        upsample->mutable_spec()->mutable_upsample()->set_upsample_mode(model::v1::UpsampleMode::UPSAMPLE_MODE_BILINEAR); // 双線形補間
        upsample->mutable_spec()->mutable_upsample()->set_scale_factor(4);                                                // 4倍のアップサンプリング
        connect(upsample, "x", "pool", "y");                                                                             // upsample.x ← pool.y

        model::v1::Node *pool = graph->add_nodes();
        pool->set_id("pool");
        pool->mutable_spec()->mutable_indexed_pooling()->set_kernel_size(2);
        pool->mutable_spec()->mutable_indexed_pooling()->set_stride(2);
        connect(pool, "x", "conv1", "y");

        connect(addConvNode(r, "conv1"), "x", "", "");
        addOutput(r, "upsample", "y");

        const StartTrainingCommand c = toStartTrainingCommand(r);
        check(c.modelGraph.has_value(), "変換(Upsample): conv1 → pool → upsample のグラフが検証を通る");
        if (c.modelGraph.has_value())
        {
            const ModelGraph &g = c.modelGraph->getGraph();
            check(g.nodes.size() == 3 && g.nodes[0].id == "upsample" && g.nodes[1].id == "pool" && g.nodes[2].id == "conv1",
                  "変換(Upsample): nodes は送った並び順のまま");
            check(g.nodes.size() == 3 && std::holds_alternative<UpsampleSpec>(g.nodes[0].spec) &&
                      std::holds_alternative<IndexedPoolingSpec>(g.nodes[1].spec),
                  "変換(Upsample): 層の種類(Upsample / IndexedPooling)");
            check(g.nodes.size() == 3 && std::holds_alternative<UpsampleSpec>(g.nodes[0].spec) &&
                      std::get<UpsampleSpec>(g.nodes[0].spec).scaleFactor == 4 &&
                      std::get<UpsampleSpec>(g.nodes[0].spec).upsampleMode == UpsampleMode::Bilinear,
                  "変換(Upsample): scale_factor(4)と upsample_mode(BILINEAR)が渡る");
            check(g.nodes.size() == 3 && g.nodes[0].inputs.size() == 1 &&
                      g.nodes[0].inputs[0].port == "x" && g.nodes[0].inputs[0].source.nodeId == "pool" &&
                      g.nodes[0].inputs[0].source.port == "y",
                  "変換(Upsample): pool の y だけを x につなぐ(indices は使わない)");
            check(c.modelGraph->getOrder() == std::vector<std::size_t>{2, 1, 0},
                  "変換(Upsample): 実行順は conv1 → pool → upsample");
            check(g.outputs.size() == 1 && g.outputs[0].nodeId == "upsample" && g.outputs[0].port == "y",
                  "変換(Upsample): outputs");
        }
    }
    {
        // CNN + Transformer の DAG。各層の値がそのまま渡ること。
        training::v1::StartTrainingRequest r = makeValidRequest();
        replaceWithTransformerGraph(r);
        const StartTrainingCommand c = toStartTrainingCommand(r);
        check(c.modelGraph.has_value(), "変換(Transformer): CNN + Transformer のグラフが検証を通る");
        if (c.modelGraph.has_value())
        {
            const ModelGraph &g = c.modelGraph->getGraph();
            const auto &patch = std::get<PatchEmbeddingSpec>(g.nodes[1].spec);
            check(patch.inChannels == 3 && patch.embedDim == 16 && patch.patchSize == 4, "変換(Transformer): PatchEmbedding の値");
            const auto &pos = std::get<PositionalEncodingSpec>(g.nodes[2].spec);
            check(pos.encodingType == PositionalEncodingType::Sinusoidal && pos.numTokens == 768 && pos.embedDim == 16,
                  "変換(Transformer): PositionalEncoding の値");
            const auto &encoder = std::get<TransformerEncoderLayerSpec>(g.nodes[3].spec);
            check(encoder.embedDim == 16 && encoder.numHeads == 4 && encoder.feedforwardDim == 64 &&
                      encoder.dropout == 0.25 && encoder.activationType == ActivationType::ReLU && !encoder.normFirst,
                  "変換(Transformer): TransformerEncoderLayer の値");
            const auto &attention = std::get<MultiHeadAttentionSpec>(g.nodes[4].spec);
            check(attention.embedDim == 16 && attention.numHeads == 2 && attention.dropout == 0.5 && !attention.bias,
                  "変換(Transformer): MultiHeadAttention の値");
            check(g.nodes[4].inputs.size() == 3 && g.nodes[4].inputs[0].port == "query" &&
                      g.nodes[4].inputs[1].port == "key" && g.nodes[4].inputs[2].port == "value",
                  "変換(Transformer): MultiHeadAttention の query / key / value の接続");
            const auto &norm = std::get<LayerNormSpec>(g.nodes[5].spec);
            check(norm.numFeatures == 16 && norm.eps == 1e-6, "変換(Transformer): LayerNorm の値");
            const auto &toMap = std::get<TokensToFeatureMapSpec>(g.nodes[6].spec);
            check(toMap.height == 24 && toMap.width == 32, "変換(Transformer): TokensToFeatureMap の値");
        }
    }
    {
        // SelfAttention と GELU
        training::v1::StartTrainingRequest r = makeValidRequest();
        TransformerNodes n = replaceWithTransformerGraph(r);
        auto *self = n.attention->mutable_spec()->mutable_self_attention();
        self->set_embed_dim(16);
        self->set_num_heads(8);
        n.attention->clear_inputs();
        connect(n.attention, "x", "encoder", "y");
        n.encoder->mutable_spec()->mutable_transformer_encoder_layer()->set_activation_type(model::v1::ACTIVATION_TYPE_GELU);
        const StartTrainingCommand c = toStartTrainingCommand(r);
        check(c.modelGraph.has_value() &&
                  std::get<SelfAttentionSpec>(c.modelGraph->getGraph().nodes[4].spec).numHeads == 8 &&
                  std::get<TransformerEncoderLayerSpec>(c.modelGraph->getGraph().nodes[3].spec).activationType == ActivationType::GELU,
              "変換(Transformer): SelfAttention と、encoder の GELU");
    }
    {
        // 合流のある DAG: conv1, conv2(どちらもグラフ入力から)→ add → モデルの出力。
        // nodes は実行順と逆に並べて送る。

        training::v1::StartTrainingRequest r = makeValidRequest();
        r.mutable_model_graph()->Clear();

        model::v1::Node *add = r.mutable_model_graph()->add_nodes();
        add->set_id("add");
        add->mutable_spec()->mutable_add()->set_alpha(0.5);
        connect(addConvNode(r, "conv1"), "x", "", "");
        connect(addConvNode(r, "conv2"), "x", "", "");
        connect(add, "x", "conv1", "y");
        connect(add, "x", "conv2", "y");

        addOutput(r, "add", "y");

        const StartTrainingCommand c = toStartTrainingCommand(r);
        check(c.modelGraph.has_value(), "変換(Add): 合流のあるグラフが検証を通る");
        if (c.modelGraph.has_value())
        {
            const ModelGraph &g = c.modelGraph->getGraph();
            check(g.nodes.size() == 3 && std::holds_alternative<AddSpec>(g.nodes[0].spec) &&
                      std::get<AddSpec>(g.nodes[0].spec).alpha == 0.5,
                  "変換(Add): AddSpec と alpha が渡る");
            check(g.nodes.size() == 3 && g.nodes[0].inputs.size() == 2 &&
                      g.nodes[0].inputs[0].port == "x" && g.nodes[0].inputs[0].source.nodeId == "conv1" &&
                      g.nodes[0].inputs[1].port == "x" && g.nodes[0].inputs[1].source.nodeId == "conv2",
                  "変換(Add): 可変長ポート x への 2 本の接続が、送った順のまま渡る");
            check(!c.modelGraph->getOrder().empty() && c.modelGraph->getOrder().back() == 0,
                  "変換(Add): add は最後に実行される");
        }
    }
    {
        // Add の alpha 未指定: proto3 では 0 と区別できないので、0 は既定の 1.0(単純な和)として扱う
        training::v1::StartTrainingRequest r = makeValidRequest();
        replaceWithMergeGraph(r, "add")->mutable_spec()->mutable_add(); // alpha は設定しない
        const StartTrainingCommand c = toStartTrainingCommand(r);
        check(c.modelGraph.has_value() && std::holds_alternative<AddSpec>(c.modelGraph->getGraph().nodes[0].spec) &&
                  std::get<AddSpec>(c.modelGraph->getGraph().nodes[0].spec).alpha == 1.0,
              "変換(Add): alpha 未指定(0)は 1.0 として扱う");
    }
    {
        // 合流のある DAG: conv1, conv2 → concat → モデルの出力。つないだ順にチャンネルが並ぶので、順番が保たれることを確かめる。
        training::v1::StartTrainingRequest r = makeValidRequest();
        replaceWithMergeGraph(r, "concat")->mutable_spec()->mutable_concat();

        const StartTrainingCommand c = toStartTrainingCommand(r);
        check(c.modelGraph.has_value(), "変換(Concat): 合流のあるグラフが検証を通る");
        if (c.modelGraph.has_value())
        {
            const ModelGraph &g = c.modelGraph->getGraph();
            check(g.nodes.size() == 3 && std::holds_alternative<ConcatSpec>(g.nodes[0].spec),
                  "変換(Concat): ConcatSpec として渡る");
            check(g.nodes.size() == 3 && g.nodes[0].inputs.size() == 2 &&
                      g.nodes[0].inputs[0].port == "x" && g.nodes[0].inputs[0].source.nodeId == "conv1" &&
                      g.nodes[0].inputs[1].port == "x" && g.nodes[0].inputs[1].source.nodeId == "conv2",
                  "変換(Concat): 可変長ポート x への 2 本の接続が、送った順のまま渡る");
            check(!c.modelGraph->getOrder().empty() && c.modelGraph->getOrder().back() == 0,
                  "変換(Concat): concat は最後に実行される");
            check(g.outputs.size() == 1 && g.outputs[0].nodeId == "concat" && g.outputs[0].port == "y",
                  "変換(Concat): outputs");
        }
    }
    {
        // seed: 未指定は nullopt、0 を含む指定値はそのまま渡る
        training::v1::StartTrainingRequest r = makeValidRequest();
        check(!toStartTrainingCommand(r).seed.has_value(), "変換: seed 未指定は nullopt");
        r.mutable_seed()->set_value(0);
        const auto zero = toStartTrainingCommand(r).seed;
        check(zero.has_value() && *zero == 0, "変換: seed = 0 は有効な値として渡る");
        r.mutable_seed()->set_value(18446744073709551615ULL);
        const auto big = toStartTrainingCommand(r).seed;
        check(big.has_value() && *big == 18446744073709551615ULL, "変換: seed は uint64 の最大値まで保持する");
    }
    {
        // resume = true はそのまま渡る(再開できるかはマッパーではなく checkTrainingJobPreconditions が見る)
        training::v1::StartTrainingRequest r = makeValidRequest();
        r.set_resume(true);
        check(toStartTrainingCommand(r).resume, "変換: resume = true");
    }
    {
        // model_name は C++ では使わないので、空でも拒否しない(ファイル名は model_id で決まる)
        training::v1::StartTrainingRequest r = makeValidRequest();
        r.set_model_name("");
        check(toStartTrainingCommand(r).modelId == "0b6f3c1e-7a2d-4c11-9e55-2f7d8a9b0c13",
              "変換: model_name が空でも model_id があれば通る");
    }
    {
        // ignore_index = 0 は正しい値として通す(拒否しない)
        training::v1::StartTrainingRequest r = makeValidRequest();
        r.mutable_data_spec()->mutable_image()->mutable_task_specs()->mutable_segmentation()->set_ignore_index(0);
        const StartTrainingCommand c = toStartTrainingCommand(r);
        check(std::get<SegmentationSpec>(std::get<ImageSpec>(c.dataSpec).taskSpecs).ignoreIndex == 0,
              "変換: ignore_index = 0 は拒否しない(Rust 側の契約で担保)");
    }

    // ---------- 拒否されるリクエスト ----------
    checkRejected([](auto &r)
                  { r.set_model_id(""); }, "model_id が空(全学習が同じ checkpoint を共有してしまう)");
    checkRejected([](auto &r)
                  { r.set_model_id("../evil"); }, "model_id にパスの区切りが含まれる");
    checkRejected([](auto &r)
                  { r.clear_model_graph(); }, "model_graph.nodes が空");
    checkRejected([](auto &r)
                  { r.mutable_model_graph()->add_nodes()->set_id("n2"); }, "層の種類が未指定");
    checkRejected([](auto &r)
                  { r.mutable_model_graph()->mutable_nodes(0)->mutable_spec()->mutable_conv2d()->set_kernel_size(0); },
                  "conv2d.kernel_size = 0");
    checkRejected([](auto &r)
                  {
                      model::v1::Node *node = r.mutable_model_graph()->add_nodes();
                      node->set_id("pool");
                      node->mutable_spec()->mutable_pooling2d()->set_kernel_size(2); },
                  "pooling_type が UNSPECIFIED");
    // Add の alpha は有限の数値に限る(理由まで確かめるため、メッセージで判定する)
    check(contains(rejectionMessage([](auto &r)
                                    { replaceWithMergeGraph(r, "add")->mutable_spec()->mutable_add()->set_alpha(
                                          std::numeric_limits<double>::infinity()); }),
                   "add.alpha は有限の数値にしてください"),
          "拒否: Add の alpha が無限大");
    check(contains(rejectionMessage([](auto &r)
                                    { replaceWithMergeGraph(r, "add")->mutable_spec()->mutable_add()->set_alpha(
                                          std::numeric_limits<double>::quiet_NaN()); }),
                   "add.alpha は有限の数値にしてください"),
          "拒否: Add の alpha が NaN");

    // Attention / Transformer の層の値
    check(contains(rejectionMessage([](auto &r)
                                    { replaceWithTransformerGraph(r).encoder->mutable_spec()->mutable_transformer_encoder_layer()->set_num_heads(3); }),
                   "transformer_encoder_layer.embed_dim(16)が num_heads(3)で割り切れません"),
          "拒否: embed_dim が num_heads で割り切れない");
    check(contains(rejectionMessage([](auto &r)
                                    { replaceWithTransformerGraph(r).attention->mutable_spec()->mutable_multi_head_attention()->set_dropout(1.0); }),
                   "multi_head_attention.dropout は 0 以上 1 未満にしてください"),
          "拒否: dropout = 1");
    check(contains(rejectionMessage([](auto &r)
                                    { replaceWithTransformerGraph(r).encoder->mutable_spec()->mutable_transformer_encoder_layer()->set_activation_type(
                                          model::v1::ACTIVATION_TYPE_SIGMOID); }),
                   "activation_type は RELU か GELU にしてください"),
          "拒否: TransformerEncoderLayer の活性化関数が RELU / GELU 以外");
    checkRejected([](auto &r)
                  { replaceWithTransformerGraph(r).pos->mutable_spec()->mutable_positional_encoding()->set_encoding_type(
                        model::v1::POSITIONAL_ENCODING_TYPE_UNSPECIFIED); },
                  "positional_encoding.encoding_type が UNSPECIFIED");
    checkRejected([](auto &r)
                  { replaceWithTransformerGraph(r).patch->mutable_spec()->mutable_patch_embedding()->set_patch_size(0); },
                  "patch_embedding.patch_size = 0");
    checkRejected([](auto &r)
                  { replaceWithTransformerGraph(r).norm->mutable_spec()->mutable_layer_norm()->set_eps(0.0); },
                  "layer_norm.eps = 0");
    check(contains(rejectionMessage([](auto &r)
                                    {
                                        TransformerNodes n = replaceWithTransformerGraph(r);
                                        n.encoder->mutable_inputs(0)->mutable_source()->set_node_id("conv1"); }),
                   "つなげない種類です"),
          "拒否: 特徴マップ(conv1.y)を TransformerEncoderLayer(トークン列)につなぐ");

    // グラフの検証(ValidatedModelGraph::create)で見つかる問題も、invalid_argument になる
    checkRejected([](auto &r)
                  { r.mutable_model_graph()->mutable_nodes(0)->set_id(""); }, "ノード ID が空");
    checkRejected([](auto &r)
                  { connect(addConvNode(r, "conv1"), "x", "conv1", "y"); }, "ノード ID が重複");
    checkRejected([](auto &r)
                  { connect(addConvNode(r, "conv/2"), "x", "conv1", "y"); }, "ノード ID に使えない文字");
    checkRejected([](auto &r)
                  { connect(addConvNode(r, "conv2"), "x", "missing", "y"); }, "存在しない参照先");
    checkRejected([](auto &r)
                  { addConvNode(r, "conv2"); }, "未接続の入力ポート");
    checkRejected([](auto &r)
                  { connect(addConvNode(r, "conv2"), "x", "conv1", "indices"); },
                  "参照先に無い出力ポート(Conv2D の indices)");
    checkRejected([](auto &r)
                  {
                      model::v1::Node *node = addConvNode(r, "conv2");
                      connect(node, "x", "conv1", "y");
                      connect(node, "x", "conv1", "y"); },
                  "1 本しかつなげないポートに 2 本");
    checkRejected([](auto &r)
                  {
                      // conv1.x ← conv2.y、conv2.x ← conv1.y
                      model::v1::PortRef *source = r.mutable_model_graph()->mutable_nodes(0)->mutable_inputs(0)->mutable_source();
                      source->set_node_id("conv2");
                      source->set_port("y");
                      connect(addConvNode(r, "conv2"), "x", "conv1", "y"); },
                  "閉路");
    checkRejected([](auto &r)
                  { r.mutable_model_graph()->clear_outputs(); }, "outputs が空");
    checkRejected([](auto &r)
                  { addOutput(r, "conv1", "y"); }, "outputs が 2 個");
    checkRejected([](auto &r)
                  { r.mutable_model_graph()->mutable_outputs(0)->set_node_id("missing"); },
                  "outputs の参照先が存在しない");

    // エラーの位置は、ノードの添字と ID で示す
    check(contains(rejectionMessage([](auto &r)
                                    { r.mutable_model_graph()->mutable_nodes(0)->mutable_spec()->mutable_conv2d()->set_kernel_size(0); }),
                   "model_graph.nodes[0](id=conv1).spec.conv2d.kernel_size"),
          "エラーの位置: model_graph.nodes[0](id=conv1).spec.conv2d.kernel_size");
    check(contains(rejectionMessage([](auto &r)
                                    { connect(addConvNode(r, "conv2"), "x", "missing", "y"); }),
                   "model_graph が不正です"),
          "エラーの位置: グラフの検証のエラーは「model_graph が不正です」で始まる");
    check(contains(rejectionMessage([](auto &r)
                                    {
                                        model::v1::Node *node = addConvNode(r, "conv2");
                                        connect(node, "x", "conv1", "y");
                                        connect(node, "z", "missing", "y"); }),
                   "model_graph.nodes[1](id=conv2).inputs[1]: 参照先のノードが存在しません: missing"),
          "エラーの位置: 入力の接続は model_graph.nodes[1](id=conv2).inputs[1]");
    check(contains(rejectionMessage([](auto &r)
                                    { addConvNode(r, "conv2"); }),
                   "model_graph.nodes[1](id=conv2) の入力ポート 'x': 必須の入力ポートがつながっていません"),
          "エラーの位置: 未接続のポートは、ノードの位置とポート名");
    check(contains(rejectionMessage([](auto &r)
                                    { r.mutable_model_graph()->mutable_nodes(0)->set_id(""); }),
                   "model_graph.nodes[0](id=): ノード ID が空です"),
          "エラーの位置: ID が空のノードは添字でわかる");
    check(contains(rejectionMessage([](auto &r)
                                    { r.mutable_model_graph()->mutable_outputs(0)->set_node_id("missing"); }),
                   "model_graph.outputs[0]: outputs の参照先のノードが存在しません: missing"),
          "エラーの位置: outputs は model_graph.outputs[0]");
    check(contains(rejectionMessage([](auto &r)
                                    {
                                        model::v1::PortRef *source = r.mutable_model_graph()->mutable_nodes(0)->mutable_inputs(0)->mutable_source();
                                        source->set_node_id("conv2");
                                        source->set_port("y");
                                        connect(addConvNode(r, "conv2"), "x", "conv1", "y"); }),
                   "model_graph: グラフに閉路があります。実行できないノード: conv1, conv2"),
          "エラーの位置: 閉路はグラフ全体の問題として、実行できないノードを示す");
    {
        // 問題が複数あるときは、最初の 1 つで止めずに、すべて報告する
        const std::string message = rejectionMessage([](auto &r)
                                                     {
                                                         connect(addConvNode(r, "conv2"), "x", "missing", "y");
                                                         r.mutable_model_graph()->mutable_outputs(0)->set_port("z"); });
        check(contains(message, "model_graph.nodes[1](id=conv2).inputs[0]") && contains(message, "model_graph.outputs[0]"),
              "エラーの位置: 複数の問題をすべて報告する");
    }
    checkRejected([](auto &r)
                  { r.clear_optimizer(); }, "optimizer が未指定");
    checkRejected([](auto &r)
                  { r.mutable_optimizer()->set_learning_rate(0.0); }, "optimizer.learning_rate = 0");
    checkRejected([](auto &r)
                  { r.mutable_optimizer()->mutable_adam()->set_eps(0.0); }, "adam.eps = 0");
    checkRejected([](auto &r)
                  { r.clear_loss(); }, "loss が未指定");
    checkRejected([](auto &r)
                  { r.set_epoch(0); }, "epoch = 0");
    checkRejected([](auto &r)
                  { r.set_batch(0); }, "batch = 0");
    checkRejected([](auto &r)
                  { r.set_dataset_path(""); }, "dataset_path が空");
    checkRejected([](auto &r)
                  { r.set_device("gpu"); }, "device が不正");
    checkRejected([](auto &r)
                  { r.clear_data_spec(); }, "data_spec が未指定");
    checkRejected([](auto &r)
                  { r.mutable_data_spec()->mutable_image()->set_input_width(0); }, "input_width = 0");
    checkRejected([](auto &r)
                  { r.mutable_data_spec()->mutable_image()->clear_task_specs(); }, "task_specs が未指定");
    checkRejected([](auto &r)
                  { r.mutable_data_spec()->mutable_image()->clear_annotation(); }, "annotation が未指定");
    checkRejected([](auto &r)
                  { r.mutable_data_spec()->mutable_image()->mutable_task_specs()->mutable_segmentation()->set_ignore_index(256); },
                  "ignore_index = 256(範囲外)");
    checkRejected([](auto &r)
                  {
                      auto *seg = r.mutable_data_spec()->mutable_image()->mutable_task_specs()->mutable_segmentation();
                      seg->set_ignore_color_enabled(true);
                      seg->set_ignore_color_g(256);
                  },
                  "ignore_color_g = 256(範囲外)");

    // ---------- TrainingStatus の変換 ----------
    check(toProtoTrainingStatus(TrainingStatus::Idle) == training::v1::TRAINING_STATUS_IDLE &&
              toProtoTrainingStatus(TrainingStatus::Running) == training::v1::TRAINING_STATUS_RUNNING &&
              toProtoTrainingStatus(TrainingStatus::Completed) == training::v1::TRAINING_STATUS_COMPLETED &&
              toProtoTrainingStatus(TrainingStatus::Failed) == training::v1::TRAINING_STATUS_FAILED &&
              toProtoTrainingStatus(TrainingStatus::Stopped) == training::v1::TRAINING_STATUS_STOPPED,
          "TrainingStatus: 5 つの状態が proto の値に対応する");

    // ---------- StreamProgressResponse ----------
    {
        // 1 エポックも終わっていない: epoch = 0、metrics は未設定
        TrainingProcessSnapshot s;
        s.status = TrainingStatus::Failed;
        s.errorMessage = "boom";
        training::v1::StreamProgressResponse res;
        fillStreamProgressResponse(s, res);
        check(res.epoch() == 0 && res.metrics_case() == training::v1::StreamProgressResponse::METRICS_NOT_SET,
              "進捗(エポックなし): epoch = 0、metrics は未設定");
        check(res.status() == training::v1::TRAINING_STATUS_FAILED && res.error_message() == "boom",
              "進捗(エポックなし): status と error_message");
    }
    {
        TrainingProcessSnapshot s;
        s.status = TrainingStatus::Running;
        s.hasEpochReport = true;
        s.latest.epoch = 4; // 0 から数えて 4 = 5 エポック終了
        s.latest.trainLoss = 0.4;
        s.latest.validation.loss = 0.3;
        s.latest.epochElapsedMs = 1200;
        s.latest.totalElapsedMs = 6000;
        s.latest.learningRate = 0.0005;
        SegmentationMetricsConfig seg{};
        seg.pixelAccuracy = 0.9;
        seg.meanIoU = 0.5;
        seg.fwIoU = 0.8;
        seg.meanClassAccuracy = 0.6;
        seg.perClassIoU = {0.9, std::nan(""), 0.1};
        s.latest.validation.taskMetrics = seg;

        training::v1::StreamProgressResponse res;
        fillStreamProgressResponse(s, res);
        check(res.epoch() == 5, "進捗: epoch は終了したエポック数(EpochReport::epoch + 1)");
        check(res.train_loss() == 0.4 && res.val_loss() == 0.3, "進捗: train_loss / val_loss");
        check(res.epoch_elapsed_ms() == 1200 && res.total_elapsed_ms() == 6000, "進捗: 経過時間");
        check(res.learning_rate() == 0.0005, "進捗: 学習率(このエポックの最後のバッチで使った値)");
        check(res.has_segmentation() && res.segmentation().miou() == 0.5 && res.segmentation().fw_iou() == 0.8,
              "進捗: segmentation の指標");
        check(res.has_segmentation() && res.segmentation().per_class_iou_size() == 3 &&
                  std::isnan(res.segmentation().per_class_iou(1)),
              "進捗: per_class_iou(NaN も含めてそのまま送る)");
    }

    // ---------- ValidateModelGraph の依頼の変換 ----------
    {
        training::v1::ValidateModelGraphRequest req;
        const training::v1::StartTrainingRequest valid = makeValidRequest();
        *req.mutable_model_graph() = valid.model_graph();
        *req.mutable_data_spec() = valid.data_spec();
        req.set_dataset_path("/data/train");

        const ModelGraphCheckRequest check1 = toModelGraphCheckRequest(req);
        check(check1.graph.nodes.size() == 1 && check1.graph.nodes[0].id == "conv1", "グラフ検証の依頼: model_graph");
        check(std::get<ImageSpec>(check1.dataSpec).inputWidth == 128, "グラフ検証の依頼: data_spec");
        check(check1.datasetPath == "/data/train", "グラフ検証の依頼: dataset_path");

        // 構造の問題は例外にしない(checkModelGraph が集めて応答で返すため)
        training::v1::ValidateModelGraphRequest unconnected = req;
        unconnected.mutable_model_graph()->mutable_nodes(0)->clear_inputs();
        bool threw = false;
        try
        {
            toModelGraphCheckRequest(unconnected);
        }
        catch (const std::exception &)
        {
            threw = true;
        }
        check(!threw, "グラフ検証の依頼: 未接続のポートがあっても例外にしない");

        // 層のパラメータの値と data_spec の未設定は、StartTraining と同じく拒否する
        training::v1::ValidateModelGraphRequest badParam = req;
        badParam.mutable_model_graph()->mutable_nodes(0)->mutable_spec()->mutable_conv2d()->set_stride(0);
        training::v1::ValidateModelGraphRequest noDataSpec = req;
        noDataSpec.clear_data_spec();
        for (const auto &[bad, label] : {std::pair{badParam, std::string("層のパラメータが不正")},
                                         std::pair{noDataSpec, std::string("data_spec がない")}})
        {
            bool rejected = false;
            try
            {
                toModelGraphCheckRequest(bad);
            }
            catch (const std::invalid_argument &)
            {
                rejected = true;
            }
            check(rejected, "グラフ検証の依頼: 拒否: " + label);
        }
    }

    // ---------- ValidateModelGraph の応答 ----------
    {
        std::vector<GraphValidationError> errors;
        errors.push_back({"pool1", "x", "参照先のノードが存在しません: enc9", 2, 1});              // 入力の接続
        errors.push_back({"unpool1", "indices", "必須の入力ポートがつながっていません", 4});         // 入力ポート単位
        errors.push_back({"head", "y", "モデルの出力のチャンネル数(3)が、クラス数(21)と一致しません", 7}); // 出力ポート単位
        errors.push_back({"", "y", "outputs の参照先のノードが存在しません: none", std::nullopt, std::nullopt, 0});
        errors.push_back({"", "", "グラフに閉路があります。実行できないノード: a, b"});           // グラフ全体

        training::v1::ValidateModelGraphResponse res;
        fillValidateModelGraphResponse(errors, res);
        check(res.violations_size() == 5, "グラフ検証の応答: 問題をすべて詰める");

        const auto &connection = res.violations(0);
        check(connection.has_node_index() && connection.node_index().value() == 2 && connection.has_input_index() &&
                  connection.input_index().value() == 1 && !connection.has_output_index(),
              "グラフ検証の応答: 入力の接続はノードと入力の添字");
        check(connection.message() == "参照先のノードが存在しません: enc9",
              "グラフ検証の応答: 入力の接続のメッセージはそのまま");

        const auto &inputPort = res.violations(1);
        check(inputPort.has_node_index() && inputPort.node_index().value() == 4 && !inputPort.has_input_index(),
              "グラフ検証の応答: ポート単位はノードの添字だけ");
        check(inputPort.message() == "ポート 'indices': 必須の入力ポートがつながっていません",
              "グラフ検証の応答: ポート単位はポート名を前に付ける(入力ポート)");
        check(res.violations(2).message() == "ポート 'y': モデルの出力のチャンネル数(3)が、クラス数(21)と一致しません",
              "グラフ検証の応答: ポート単位はポート名を前に付ける(出力ポート)");

        const auto &output = res.violations(3);
        check(!output.has_node_index() && output.has_output_index() && output.output_index().value() == 0 &&
                  output.message() == "outputs の参照先のノードが存在しません: none",
              "グラフ検証の応答: outputs の問題は outputs の添字だけ");

        const auto &whole = res.violations(4);
        check(!whole.has_node_index() && !whole.has_input_index() && !whole.has_output_index(),
              "グラフ検証の応答: グラフ全体の問題は添字なし");
    }

    // ---- loss のクラスごとの値(docs/issues/2026-12-23/損失のクラスごとの重みと除外.md) ----
    {
        training::v1::StartTrainingRequest r = makeValidRequest();
        auto *ce = r.mutable_loss()->mutable_cross_entropy();
        ce->add_class_weights(0.1);
        ce->add_class_weights(1.0);
        ce->add_class_weights(5.0);
        const StartTrainingCommand c = toStartTrainingCommand(r);
        const auto *config = std::get_if<CrossEntropyConfig>(&c.loss);
        check(config != nullptr && config->classWeights == std::vector<double>{0.1, 1.0, 5.0},
              "変換: CrossEntropy の class_weights");
    }
    {
        training::v1::StartTrainingRequest r = makeValidRequest();
        auto *dice = r.mutable_loss()->mutable_dice();
        dice->add_excluded_classes(0);
        const StartTrainingCommand c = toStartTrainingCommand(r);
        const auto *config = std::get_if<DiceLossConfig>(&c.loss);
        check(config != nullptr && config->excludedClasses == std::vector<uint32_t>{0},
              "変換: Dice の excluded_classes");
    }
    {
        training::v1::StartTrainingRequest r = makeValidRequest();
        auto *focal = r.mutable_loss()->mutable_focal();
        focal->set_gamma(2.0);
        focal->set_alpha(0.25);
        focal->add_class_alpha(0.1);
        focal->add_class_alpha(0.9);
        const StartTrainingCommand c = toStartTrainingCommand(r);
        const auto *config = std::get_if<FocalLossConfig>(&c.loss);
        check(config != nullptr && config->classAlpha == std::vector<double>{0.1, 0.9}, "変換: Focal の class_alpha");
    }
    {
        training::v1::StartTrainingRequest r = makeValidRequest();
        auto *combo = r.mutable_loss()->mutable_combo();
        combo->set_alpha(0.5);
        combo->add_excluded_classes(0);
        const StartTrainingCommand c = toStartTrainingCommand(r);
        const auto *config = std::get_if<ComboLossConfig>(&c.loss);
        check(config != nullptr && config->excludedClasses == std::vector<uint32_t>{0},
              "変換: Combo の excluded_classes");
    }

    // 値の範囲の違反は INVALID_ARGUMENT(std::invalid_argument)
    {
        const auto rejects = [](const std::function<void(training::v1::StartTrainingRequest &)> &mutate)
        {
            training::v1::StartTrainingRequest r = makeValidRequest();
            mutate(r);
            try
            {
                toStartTrainingCommand(r);
            }
            catch (const std::invalid_argument &)
            {
                return true;
            }
            return false;
        };
        check(rejects([](auto &r)
                      {
                          auto *ce = r.mutable_loss()->mutable_cross_entropy();
                          ce->add_class_weights(-1.0);
                          ce->add_class_weights(1.0);
                      }),
              "拒否: class_weights が負");
        check(rejects([](auto &r)
                      {
                          auto *ce = r.mutable_loss()->mutable_cross_entropy();
                          ce->add_class_weights(0.0);
                          ce->add_class_weights(0.0);
                      }),
              "拒否: class_weights がすべて 0");
        check(rejects([](auto &r)
                      {
                          auto *ce = r.mutable_loss()->mutable_cross_entropy();
                          ce->add_class_weights(std::numeric_limits<double>::infinity());
                      }),
              "拒否: class_weights が有限でない");
        check(rejects([](auto &r)
                      {
                          auto *focal = r.mutable_loss()->mutable_focal();
                          focal->set_gamma(2.0);
                          focal->set_alpha(0.25);
                          focal->add_class_alpha(1.5);
                      }),
              "拒否: class_alpha が 1 より大きい");
        check(rejects([](auto &r)
                      {
                          auto *dice = r.mutable_loss()->mutable_dice();
                          dice->add_excluded_classes(0);
                          dice->add_excluded_classes(0);
                      }),
              "拒否: excluded_classes の重複");
    }

    // クラス数との照合(学習の開始時に TrainingJob が使う)
    {
        CrossEntropyConfig ce;
        ce.classWeights = {1.0, 1.0};
        check(lossClassCountErrors(ce, 2).empty(), "照合: 重みの数 = クラス数なら問題なし");
        check(lossClassCountErrors(ce, 3).size() == 1, "照合: 重みの数 ≠ クラス数");
        check(lossClassCountErrors(CrossEntropyConfig{}, 3).empty(), "照合: 重みを入れなければ問題なし");

        DiceLossConfig dice;
        dice.excludedClasses = {3};
        check(!lossClassCountErrors(dice, 3).empty(), "照合: 除外の ID がクラス数の範囲外");
        dice.excludedClasses = {0, 1, 2};
        check(!lossClassCountErrors(dice, 3).empty(), "照合: 全部のクラスは外せない");
        dice.excludedClasses = {0};
        check(lossClassCountErrors(dice, 3).empty(), "照合: 背景だけを外すのは問題なし");

        FocalLossConfig focal{2.0, 0.25, {0.1, 0.9}};
        check(lossClassCountErrors(focal, 3).size() == 1, "照合: α の数 ≠ クラス数");
    }

    if (failureCount == 0)
    {
        std::cout << "All training proto mapper tests passed." << std::endl;
        return 0;
    }
    std::cout << failureCount << " test(s) failed." << std::endl;
    return 1;
}
