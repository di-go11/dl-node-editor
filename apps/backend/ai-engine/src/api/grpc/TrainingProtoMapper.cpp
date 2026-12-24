#include "api/grpc/TrainingProtoMapper.hpp"

#include "training/entities/domain_objects/LossClassSettings.hpp"

#include "checkpoint/entities/ModelId.hpp"
#include "training/entities/domain_objects/FloatPrecision.hpp"
#include "training/entities/domain_objects/model_graph/dag/GraphValidation.hpp"
#include "training/entities/utils/Overloaded.hpp"

#include <cmath>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <variant>
#include <vector>

namespace
{
    [[noreturn]] void invalid(const std::string &message)
    {
        throw std::invalid_argument("StartTrainingRequest: " + message);
    }

    void requirePositive(int64_t value, const std::string &name)
    {
        if (value < 1)
        {
            invalid(name + " は 1 以上にしてください(" + std::to_string(value) + ")");
        }
    }

    void requireNonNegative(int64_t value, const std::string &name)
    {
        if (value < 0)
        {
            invalid(name + " は 0 以上にしてください(" + std::to_string(value) + ")");
        }
    }

    void requireGreaterThanZero(double value, const std::string &name)
    {
        if (!(value > 0.0))
        {
            invalid(name + " は 0 より大きくしてください(" + std::to_string(value) + ")");
        }
    }

    // dropout の確率。1 にするとすべて 0 になって学習できないので、1 は含めない。
    void requireProbability(double value, const std::string &name)
    {
        if (!(value >= 0.0 && value < 1.0))
        {
            invalid(name + " は 0 以上 1 未満にしてください(" + std::to_string(value) + ")");
        }
    }

    // multi-head attention では embed_dim をヘッドの数で等分する。
    void requireHeadsDivide(int64_t embedDim, int64_t numHeads, const std::string &at)
    {
        requirePositive(embedDim, at + ".embed_dim");
        requirePositive(numHeads, at + ".num_heads");
        if (embedDim % numHeads != 0)
        {
            invalid(at + ".embed_dim(" + std::to_string(embedDim) + ")が num_heads(" +
                    std::to_string(numHeads) + ")で割り切れません");
        }
    }

    // model_id は checkpoint のファイル名(<model_id>_last.pt)に使われる。
    // 空だと全学習が同じファイルを共有し、別モデルの重みから黙って再開してしまうため拒否する。
    // 形の規則(英数字・'-'・'_' のみ)は checkpoint/entities/ModelId.hpp にまとめてある(削除と共通)。
    void validateModelId(const std::string &modelId)
    {
        if (modelId.empty())
        {
            invalid("model_id が空です");
        }
        if (!isValidModelId(modelId))
        {
            invalid("model_id に使えない文字が含まれています(英数字・'-'・'_' のみ): " + modelId);
        }
    }

    // ---- model_graph ----

    NodeSpec toLayer(const model::v1::NodeSpec &layer, const std::string &at)
    {
        switch (layer.params_case())
        {
        case model::v1::NodeSpec::kConv2D:
        {
            const auto &p = layer.conv2d();
            Conv2DSpec conv;
            conv.inChannels = p.in_channels();
            conv.outChannels = p.out_channels();
            conv.kernelSize = p.kernel_size();
            conv.stride = p.stride();
            conv.padding = p.padding();
            conv.dilation = p.dilation();
            requirePositive(conv.inChannels, at + ".conv2d.in_channels");
            requirePositive(conv.outChannels, at + ".conv2d.out_channels");
            requirePositive(conv.kernelSize, at + ".conv2d.kernel_size");
            requirePositive(conv.stride, at + ".conv2d.stride");
            requireNonNegative(conv.padding, at + ".conv2d.padding");
            requirePositive(conv.dilation, at + ".conv2d.dilation");
            return NodeSpec{conv};
        }
        case model::v1::NodeSpec::kPooling2D:
        {
            const auto &p = layer.pooling2d();
            PoolingSpec pool;
            switch (p.pooling_type())
            {
            case model::v1::POOLING_TYPE_MAX:
                pool.type = PoolingType::Max;
                break;
            case model::v1::POOLING_TYPE_AVERAGE:
                pool.type = PoolingType::Average;
                break;
            default:
                invalid(at + ".pooling2d.pooling_type が指定されていません");
            }
            pool.kernelSize = p.kernel_size();
            pool.stride = p.stride();
            pool.padding = p.padding();
            requirePositive(pool.kernelSize, at + ".pooling2d.kernel_size");
            requirePositive(pool.stride, at + ".pooling2d.stride");
            requireNonNegative(pool.padding, at + ".pooling2d.padding");
            return NodeSpec{pool};
        }
        case model::v1::NodeSpec::kBatchNorm:
        {
            const auto &p = layer.batch_norm();
            BatchNormSpec bn;
            bn.numFeatures = p.num_features();
            bn.eps = p.eps();
            bn.momentum = p.momentum();
            requirePositive(bn.numFeatures, at + ".batch_norm.num_features");
            requireGreaterThanZero(bn.eps, at + ".batch_norm.eps");
            return NodeSpec{bn};
        }
        case model::v1::NodeSpec::kLinear:
        {
            const auto &p = layer.linear();
            LinearSpec linear;
            linear.inFeatures = p.in_features();
            linear.outFeatures = p.out_features();
            linear.bias = p.bias();
            requirePositive(linear.inFeatures, at + ".linear.in_features");
            requirePositive(linear.outFeatures, at + ".linear.out_features");
            return NodeSpec{linear};
        }
        case model::v1::NodeSpec::kActivation:
        {
            const auto &p = layer.activation();
            ActivationSpec activation;
            switch (p.activation_type())
            {
            case model::v1::ACTIVATION_TYPE_RELU:
                activation.activationType = ActivationType::ReLU;
                break;
            case model::v1::ACTIVATION_TYPE_SIGMOID:
                activation.activationType = ActivationType::Sigmoid;
                break;
            case model::v1::ACTIVATION_TYPE_SOFTMAX:
                activation.activationType = ActivationType::Softmax;
                break;
            case model::v1::ACTIVATION_TYPE_TANH:
                activation.activationType = ActivationType::Tanh;
                break;
            case model::v1::ACTIVATION_TYPE_GELU:
                activation.activationType = ActivationType::GELU;
                break;
            default:
                invalid(at + ".activation.activation_type が指定されていません");
            }
            activation.dim = p.dim();
            return NodeSpec{activation};
        }
        case model::v1::NodeSpec::kIndexedPooling:
        {
            const auto &p = layer.indexed_pooling();
            IndexedPoolingSpec pool;
            pool.kernelSize = p.kernel_size();
            pool.stride = p.stride();
            pool.padding = p.padding();
            requirePositive(pool.kernelSize, at + ".indexed_pooling.kernel_size");
            requirePositive(pool.stride, at + ".indexed_pooling.stride");
            requireNonNegative(pool.padding, at + ".indexed_pooling.padding");
            return NodeSpec{pool};
        }
        case model::v1::NodeSpec::kUnpooling:
        {
            const auto &p = layer.unpooling();
            UnpoolingSpec unpool;
            unpool.kernelSize = p.kernel_size();
            unpool.stride = p.stride();
            unpool.padding = p.padding();
            requirePositive(unpool.kernelSize, at + ".unpooling.kernel_size");
            requirePositive(unpool.stride, at + ".unpooling.stride");
            requireNonNegative(unpool.padding, at + ".unpooling.padding");
            return NodeSpec{unpool};
        }
        case model::v1::NodeSpec::kUpsample:
        {
            const auto &p = layer.upsample();
            UpsampleSpec upsample;
            switch (p.upsample_mode())
            {
            case model::v1::UPSAMPLE_MODE_NEAREST:
                upsample.upsampleMode = UpsampleMode::Nearest;
                break;
            case model::v1::UPSAMPLE_MODE_BILINEAR:
                upsample.upsampleMode = UpsampleMode::Bilinear;
                break;
            default:
                invalid(at + ".upsample.upsample_mode が指定されていません");
            }
            upsample.scaleFactor = p.scale_factor();
            requirePositive(upsample.scaleFactor, at + ".upsample.scale_factor");
            return NodeSpec{upsample};
        }
        case model::v1::NodeSpec::kAdd:
        {
            const auto &p = layer.add();
            AddSpec add;
            // proto3 の数値は未指定だと 0 になる。alpha = 0 は「足さない」で意味がないので、0 は未指定として既定の 1.0 にする。
            if (p.alpha() != 0.0)
            {
                add.alpha = p.alpha();
            }
            if (!std::isfinite(add.alpha))
            {
                invalid(at + ".add.alpha は有限の数値にしてください");
            }
            return NodeSpec{add};
        }
        case model::v1::NodeSpec::kConcat:
            return NodeSpec{ConcatSpec{}};
        case model::v1::NodeSpec::kPatchEmbedding:
        {
            const auto &p = layer.patch_embedding();
            PatchEmbeddingSpec patch;
            patch.inChannels = p.in_channels();
            patch.embedDim = p.embed_dim();
            patch.patchSize = p.patch_size();
            requirePositive(patch.inChannels, at + ".patch_embedding.in_channels");
            requirePositive(patch.embedDim, at + ".patch_embedding.embed_dim");
            requirePositive(patch.patchSize, at + ".patch_embedding.patch_size");
            return NodeSpec{patch};
        }
        case model::v1::NodeSpec::kTokensToFeatureMap:
        {
            const auto &p = layer.tokens_to_feature_map();
            TokensToFeatureMapSpec toMap;
            toMap.height = p.height();
            toMap.width = p.width();
            requirePositive(toMap.height, at + ".tokens_to_feature_map.height");
            requirePositive(toMap.width, at + ".tokens_to_feature_map.width");
            return NodeSpec{toMap};
        }
        case model::v1::NodeSpec::kPositionalEncoding:
        {
            const auto &p = layer.positional_encoding();
            PositionalEncodingSpec encoding;
            switch (p.encoding_type())
            {
            case model::v1::POSITIONAL_ENCODING_TYPE_LEARNED:
                encoding.encodingType = PositionalEncodingType::Learned;
                break;
            case model::v1::POSITIONAL_ENCODING_TYPE_SINUSOIDAL:
                encoding.encodingType = PositionalEncodingType::Sinusoidal;
                break;
            default:
                invalid(at + ".positional_encoding.encoding_type が指定されていません");
            }
            encoding.numTokens = p.num_tokens();
            encoding.embedDim = p.embed_dim();
            requirePositive(encoding.numTokens, at + ".positional_encoding.num_tokens");
            requirePositive(encoding.embedDim, at + ".positional_encoding.embed_dim");
            return NodeSpec{encoding};
        }
        case model::v1::NodeSpec::kLayerNorm:
        {
            const auto &p = layer.layer_norm();
            LayerNormSpec norm;
            norm.numFeatures = p.num_features();
            norm.eps = p.eps();
            requirePositive(norm.numFeatures, at + ".layer_norm.num_features");
            requireGreaterThanZero(norm.eps, at + ".layer_norm.eps");
            return NodeSpec{norm};
        }
        case model::v1::NodeSpec::kSelfAttention:
        {
            const auto &p = layer.self_attention();
            SelfAttentionSpec attention;
            attention.embedDim = p.embed_dim();
            attention.numHeads = p.num_heads();
            attention.dropout = p.dropout();
            attention.bias = p.bias();
            requireHeadsDivide(attention.embedDim, attention.numHeads, at + ".self_attention");
            requireProbability(attention.dropout, at + ".self_attention.dropout");
            return NodeSpec{attention};
        }
        case model::v1::NodeSpec::kMultiHeadAttention:
        {
            const auto &p = layer.multi_head_attention();
            MultiHeadAttentionSpec attention;
            attention.embedDim = p.embed_dim();
            attention.numHeads = p.num_heads();
            attention.dropout = p.dropout();
            attention.bias = p.bias();
            requireHeadsDivide(attention.embedDim, attention.numHeads, at + ".multi_head_attention");
            requireProbability(attention.dropout, at + ".multi_head_attention.dropout");
            return NodeSpec{attention};
        }
        case model::v1::NodeSpec::kTransformerEncoderLayer:
        {
            const auto &p = layer.transformer_encoder_layer();
            TransformerEncoderLayerSpec encoder;
            encoder.embedDim = p.embed_dim();
            encoder.numHeads = p.num_heads();
            encoder.feedforwardDim = p.feedforward_dim();
            encoder.dropout = p.dropout();
            encoder.normFirst = p.norm_first();
            switch (p.activation_type())
            {
            case model::v1::ACTIVATION_TYPE_RELU:
                encoder.activationType = ActivationType::ReLU;
                break;
            case model::v1::ACTIVATION_TYPE_GELU:
                encoder.activationType = ActivationType::GELU;
                break;
            default:
                invalid(at + ".transformer_encoder_layer.activation_type は RELU か GELU にしてください");
            }
            requireHeadsDivide(encoder.embedDim, encoder.numHeads, at + ".transformer_encoder_layer");
            requirePositive(encoder.feedforwardDim, at + ".transformer_encoder_layer.feedforward_dim");
            requireProbability(encoder.dropout, at + ".transformer_encoder_layer.dropout");
            return NodeSpec{encoder};
        }
        case model::v1::NodeSpec::PARAMS_NOT_SET:
            break;
        }
        invalid(at + " の層の種類が指定されていません");
    }

    // ノードの位置の表記。添字だけでは探しにくいので、ノード ID も付ける。
    std::string nodeLocation(std::size_t index, const std::string &id)
    {
        return "model_graph.nodes[" + std::to_string(index) + "](id=" + id + ")";
    }

    ModelGraph toModelGraph(const model::v1::ModelGraph &graph)
    {
        ModelGraph result;
        for (int i = 0; i < graph.nodes_size(); i++)
        {
            const auto &node = graph.nodes(i);
            const std::string at = nodeLocation(static_cast<std::size_t>(i), node.id());
            GraphNode out{node.id(), toLayer(node.spec(), at + ".spec"), {}};
            for (const auto &input : node.inputs())
            {
                out.inputs.push_back(NodeInput{
                    input.port(),
                    PortRef{input.source().node_id(), input.source().port()},
                });
            }
            result.nodes.push_back(std::move(out));
        }
        for (int i = 0; i < graph.outputs_size(); i++)
        {
            result.outputs.push_back(PortRef{
                graph.outputs(i).node_id(),
                graph.outputs(i).port(),
            });
        }

        return result;
    }

    // グラフの検証で見つかった問題の位置を、リクエストの中の位置で表す。
    //   入力の接続の問題: model_graph.nodes[3](id=enc2_pool).inputs[1]
    //   ポート単位の問題(未接続など): model_graph.nodes[3](id=enc2_pool) の入力ポート 'x'
    //   outputs の問題: model_graph.outputs[0]
    //   グラフ全体の問題(ノードが空、閉路など): model_graph
    std::string locationOf(const GraphValidationError &error, const ModelGraph &graph)
    {
        if (error.outputIndex.has_value())
        {
            return "model_graph.outputs[" + std::to_string(*error.outputIndex) + "]";
        }
        if (!error.nodeIndex.has_value())
        {
            return "model_graph";
        }

        std::string at = nodeLocation(*error.nodeIndex, graph.nodes[*error.nodeIndex].id);
        if (error.inputIndex.has_value())
        {
            at += ".inputs[" + std::to_string(*error.inputIndex) + "]";
        }
        else if (!error.port.empty())
        {
            at += " の入力ポート '" + error.port + "'";
        }
        return at;
    }

    // proto のグラフを詰め替えて検証する。問題があれば、見つかったものをすべて 1 つの invalid_argument にまとめる。
    ValidatedModelGraph toValidatedModelGraph(const model::v1::ModelGraph &proto)
    {
        const ModelGraph graph = toModelGraph(proto);

        const std::vector<GraphValidationError> errors = validateGraphStructure(graph);
        if (!errors.empty())
        {
            std::string message = "model_graph が不正です:";
            for (const auto &error : errors)
            {
                message += "\n  - " + locationOf(error, graph) + ": " + error.message;
            }
            invalid(message);
        }

        return ValidatedModelGraph::create(graph);
    }

    // ---- optimizer / lr_scheduler /loss ----

    OptimizerConfig toOptimizer(const training::v1::OptimizerConfig &optimizer)
    {

        OptimizerConfig result;
        switch (optimizer.config_case())
        {
        case training::v1::OptimizerConfig::kAdam:
        {
            const auto &p = optimizer.adam();
            AdamOptimizerConfig c;
            c.weightDecay = p.weight_decay();
            c.beta1 = p.beta1();
            c.beta2 = p.beta2();
            c.eps = p.eps();
            requireGreaterThanZero(c.eps, "optimizer.adam.eps");
            result.kind = c;
            break;
        }
        case training::v1::OptimizerConfig::kAdamW:
        {
            const auto &p = optimizer.adam_w();
            AdamWOptimizerConfig c;
            c.weightDecay = p.weight_decay();
            c.beta1 = p.beta1();
            c.beta2 = p.beta2();
            result.kind = c;
            break;
        }
        case training::v1::OptimizerConfig::kSgd:
        {
            const auto &p = optimizer.sgd();
            SGDOptimizerConfig c;
            c.weightDecay = p.weight_decay();
            c.momentum = p.momentum();
            c.nesterov = p.nesterov();
            result.kind = c;
            break;
        }
        case training::v1::OptimizerConfig::CONFIG_NOT_SET:
            invalid("optimizer の種類が指定されていません");
            break;
        }
        result.learningRate = optimizer.learning_rate();
        requireGreaterThanZero(result.learningRate, "optimizer.learning_rate");
        return result;
    }

    LearningRateSchedulerConfig toLrScheduler(const training::v1::LearningRateSchedulerConfig &scheduler)
    {
        LearningRateSchedulerConfig result;
        switch (scheduler.config_case())
        {
        case training::v1::LearningRateSchedulerConfig::kNone:
        {
            break;
        }
        case training::v1::LearningRateSchedulerConfig::kPoly:
        {
            const auto &s = scheduler.poly();
            PolyLearningRateSchedulerConfig c;
            c.power = s.power();
            result.scheduler = c;
            break;
        }
        case training::v1::LearningRateSchedulerConfig::kCosine:
        {
            const auto &s = scheduler.cosine();
            CosineLearningRateSchedulerConfig c;
            c.minLR = s.min_lr();
            result.scheduler = c;
            break;
        }
        case training::v1::LearningRateSchedulerConfig::kStep:
        {
            const auto &s = scheduler.step();
            StepLearningRateSchedulerConfig c;
            c.gamma = s.gamma();
            c.stepSize = s.step_size();
            result.scheduler = c;
            break;
        }
        case training::v1::LearningRateSchedulerConfig::CONFIG_NOT_SET:
        {
            break;
        }
        }
        switch (scheduler.update_interval())
        {
        case training::v1::LEARNING_RATE_UPDATE_INTERVAL_PER_BATCH:
        {
            result.updateInterval = LearningRateUpdateInterval::PerBatch;
            break;
        }
        case training::v1::LEARNING_RATE_UPDATE_INTERVAL_PER_EPOCH:
        {
            result.updateInterval = LearningRateUpdateInterval::PerEpoch;
            break;
        }
        default:
            invalid("lr_scheduler.update_interval: unknown value");
        }
        result.warmupEpochs = scheduler.warmup_epochs();
        return result;
    }

    // デバイスとの組み合わせ(bf16 は対応 GPU のみ)は、学習開始前に TrainingJob で確かめる。
    FloatPrecision toFloatPrecision(training::v1::FloatPrecision precision)
    {
        switch (precision)
        {
        case training::v1::FLOAT_PRECISION_FP32:
            return FloatPrecision::FP32;
        case training::v1::FLOAT_PRECISION_BF16:
            return FloatPrecision::BF16;
        default:
            invalid("float_precision: unknown value");
        }
    }

    SnapshotConfig toSnapshotConfig(const training::v1::StartTrainingRequest &request)
    {
        SnapshotConfig config; // 未設定なら既定(固定のエポック・fp32)
        if (!request.has_snapshot())
        {
            return config;
        }
        const training::v1::SnapshotConfig &snapshot = request.snapshot();
        switch (snapshot.policy())
        {
        case training::v1::SNAPSHOT_POLICY_FIXED:
            config.policy = SnapshotPolicy::Fixed;
            break;
        case training::v1::SNAPSHOT_POLICY_NONE:
            config.policy = SnapshotPolicy::None;
            break;
        case training::v1::SNAPSHOT_POLICY_FIXED_AND_BEST:
            config.policy = SnapshotPolicy::FixedAndBest;
            break;
        default:
            invalid("snapshot.policy: unknown value");
        }
        switch (snapshot.precision())
        {
        case training::v1::SNAPSHOT_PRECISION_FP32:
            config.precision = SnapshotPrecision::FP32;
            break;
        case training::v1::SNAPSHOT_PRECISION_FP16:
            config.precision = SnapshotPrecision::FP16;
            break;
        default:
            invalid("snapshot.precision: unknown value");
        }
        config.bestMinInterval = snapshot.best_min_interval();
        return config;
    }

    training::v1::SnapshotPrecision toProtoSnapshotPrecision(SnapshotPrecision precision)
    {
        return precision == SnapshotPrecision::FP16 ? training::v1::SNAPSHOT_PRECISION_FP16
                                                    : training::v1::SNAPSHOT_PRECISION_FP32;
    }

    template <typename Setter>
    void setIfPresent(const std::optional<double> &value, Setter mutableField)
    {
        if (value.has_value())
        {
            mutableField()->set_value(*value);
        }
    }

    void fillModelStats(const ModelStatsReport &stats, training::v1::ModelStats &out)
    {
        for (const LayerEpochStats &layer : stats.layers)
        {
            training::v1::LayerEpochStats *l = out.add_layers();
            l->set_node_id(layer.nodeId);
            setIfPresent(layer.gradNormMean, [l] { return l->mutable_grad_norm_mean(); });
            setIfPresent(layer.gradNormMax, [l] { return l->mutable_grad_norm_max(); });
            l->set_weight_norm(layer.weightNorm);
            setIfPresent(layer.updateRatio, [l] { return l->mutable_update_ratio(); });
            l->set_nonfinite_batches(layer.nonfiniteBatches);
            setIfPresent(layer.distanceFromInit, [l] { return l->mutable_distance_from_init(); });
            setIfPresent(layer.cosineToInit, [l] { return l->mutable_cosine_to_init(); });
            setIfPresent(layer.distanceFromPrevious, [l] { return l->mutable_distance_from_previous(); });
        }
        for (const ParameterEpochStats &param : stats.parameters)
        {
            training::v1::ParameterEpochStats *p = out.add_parameters();
            p->set_node_id(param.nodeId);
            p->set_name(param.name);
            p->set_is_buffer(param.isBuffer);
            for (const std::int64_t dim : param.shape)
            {
                p->add_shape(dim);
            }
            p->set_numel(param.numel);
            p->set_l2_norm(param.l2Norm);
            p->set_mean(param.mean);
            p->set_std(param.std);
            p->set_min(param.min);
            p->set_max(param.max);
            p->set_near_zero_ratio(param.nearZeroRatio);
            for (const std::uint64_t count : param.histogram)
            {
                p->add_histogram(count);
            }
        }
        for (const ChannelVector &channel : stats.channels)
        {
            training::v1::ChannelVector *c = out.add_channels();
            c->set_node_id(channel.nodeId);
            c->set_name(channel.name);
            c->set_is_buffer(channel.isBuffer);
            c->set_reduction(channel.reduction == ChannelReduction::OutNorm ? training::v1::CHANNEL_REDUCTION_OUT_NORM
                                                                            : training::v1::CHANNEL_REDUCTION_VALUES);
            c->mutable_values()->Add(channel.values.begin(), channel.values.end());
        }
        setIfPresent(stats.gradNormMean, [&out] { return out.mutable_grad_norm_mean(); });
        setIfPresent(stats.gradNormMax, [&out] { return out.mutable_grad_norm_max(); });
    }

    LossConfig toLossVariant(const training::v1::LossConfig &loss)
    {
        switch (loss.config_case())
        {
        case training::v1::LossConfig::kCrossEntropy:
        {
            CrossEntropyConfig c;
            c.classWeights.assign(loss.cross_entropy().class_weights().begin(),
                                  loss.cross_entropy().class_weights().end());
            return c;
        }
        case training::v1::LossConfig::kMse:
            return MseLossConfig{};
        case training::v1::LossConfig::kDice:
        {
            DiceLossConfig c;
            c.excludedClasses.assign(loss.dice().excluded_classes().begin(), loss.dice().excluded_classes().end());
            return c;
        }
        case training::v1::LossConfig::kFocal:
        {
            FocalLossConfig c;
            c.gamma = loss.focal().gamma();
            c.alpha = loss.focal().alpha();
            c.classAlpha.assign(loss.focal().class_alpha().begin(), loss.focal().class_alpha().end());
            return c;
        }
        case training::v1::LossConfig::kCombo:
        {
            ComboLossConfig c;
            c.alpha = loss.combo().alpha();
            c.excludedClasses.assign(loss.combo().excluded_classes().begin(), loss.combo().excluded_classes().end());
            return c;
        }
        case training::v1::LossConfig::kBoundary:
            return BoundaryLossConfig{};
        case training::v1::LossConfig::CONFIG_NOT_SET:
            break;
        }
        invalid("loss の種類が指定されていません");
    }

    // クラスごとの値の範囲もここで確かめる。クラス数との照合は、色表を読んだあと(TrainingJob)で行う
    LossConfig toLoss(const training::v1::LossConfig &loss)
    {
        LossConfig config = toLossVariant(loss);
        const std::vector<std::string> errors = lossClassValueErrors(config);
        if (!errors.empty())
        {
            std::string message = "loss: ";
            for (size_t i = 0; i < errors.size(); ++i)
            {
                message += (i == 0 ? "" : " / ") + errors[i];
            }
            invalid(message);
        }
        return config;
    }

    // ---- data_spec ----

    ImageAnnotationConfig toAnnotation(const training::v1::ImageAnnotationConfig &annotation)
    {
        switch (annotation.config_case())
        {
        case training::v1::ImageAnnotationConfig::kPascalVoc:
        {
            PascalVocConfig c;
            c.includeDifficult = annotation.pascal_voc().include_difficult();
            return c;
        }
        case training::v1::ImageAnnotationConfig::kOriginal:
            return OriginalConfig{};
        case training::v1::ImageAnnotationConfig::CONFIG_NOT_SET:
            break;
        }
        invalid("data_spec.image.annotation の形式が指定されていません");
    }

    ImageTaskSpecs toTaskSpecs(const training::v1::ImageTaskSpecs &taskSpecs)
    {
        switch (taskSpecs.spec_case())
        {
        case training::v1::ImageTaskSpecs::kSegmentation:
        {
            const uint32_t ignoreIndex = taskSpecs.segmentation().ignore_index();
            if (ignoreIndex > 255)
            {
                invalid("data_spec.image.task_specs.segmentation.ignore_index は 0〜255 にしてください(" +
                        std::to_string(ignoreIndex) + ")");
            }
            SegmentationSpec spec;
            spec.ignoreIndex = static_cast<uint8_t>(ignoreIndex);

            const auto &segmentation = taskSpecs.segmentation();
            if (segmentation.ignore_color_enabled())
            {
                const auto component = [](const uint32_t value, const char *name) -> uint8_t
                {
                    if (value > 255)
                    {
                        invalid(std::string("data_spec.image.task_specs.segmentation.") + name +
                                " は 0〜255 にしてください(" + std::to_string(value) + ")");
                    }
                    return static_cast<uint8_t>(value);
                };
                spec.ignoreColor = RgbColor(component(segmentation.ignore_color_r(), "ignore_color_r"),
                                            component(segmentation.ignore_color_g(), "ignore_color_g"),
                                            component(segmentation.ignore_color_b(), "ignore_color_b"));
            }
            return spec;
        }
        case training::v1::ImageTaskSpecs::kObjectDetection:
            return ObjectDetectionSpec{};
        case training::v1::ImageTaskSpecs::kClassification:
            return ClassificationSpec{};
        case training::v1::ImageTaskSpecs::SPEC_NOT_SET:
            break;
        }
        invalid("data_spec.image.task_specs のタスクが指定されていません");
    }

    DataSpec toDataSpec(const training::v1::DataSpec &dataSpec)
    {
        switch (dataSpec.spec_case())
        {
        case training::v1::DataSpec::kImage:
        {
            const auto &p = dataSpec.image();
            ImageSpec spec;
            spec.annotation = toAnnotation(p.annotation());
            spec.inputWidth = p.input_width();
            spec.inputHeight = p.input_height();
            spec.taskSpecs = toTaskSpecs(p.task_specs());
            requirePositive(static_cast<int64_t>(spec.inputWidth), "data_spec.image.input_width");
            requirePositive(static_cast<int64_t>(spec.inputHeight), "data_spec.image.input_height");
            return spec;
        }
        case training::v1::DataSpec::SPEC_NOT_SET:
            break;
        }
        invalid("data_spec のデータの種類が指定されていません");
    }

    // ---- metrics ----

    void fillMetrics(const TaskMetrics &metrics, training::v1::StreamProgressResponse &response)
    {
        std::visit(
            Overloaded{
                [&](const SegmentationMetricsConfig &s)
                {
                    training::v1::SegmentationMetrics *out = response.mutable_segmentation();
                    out->set_pixel_acc(s.pixelAccuracy);
                    out->set_miou(s.meanIoU);
                    out->set_fw_iou(s.fwIoU);
                    out->set_mean_class_accuracy(s.meanClassAccuracy);
                    out->mutable_confusion_matrix()->Add(s.confusionMatrix.begin(), s.confusionMatrix.end());
                    out->mutable_per_class_iou()->Add(s.perClassIoU.begin(), s.perClassIoU.end());
                },
                [&](const ClassificationMetricsConfig &c)
                {
                    training::v1::ClassificationMetrics *out = response.mutable_classification();
                    out->set_accuracy(c.accuracy);
                    out->set_macro_f1(c.macroF1);
                    out->mutable_per_class_accuracy()->Add(c.perClassAccuracy.begin(), c.perClassAccuracy.end());
                },
            },
            metrics);
    }
}

StartTrainingCommand toStartTrainingCommand(const training::v1::StartTrainingRequest &request)
{
    StartTrainingCommand command;

    // model_name は表示用の名前で、C++ 側では使わない(ファイル名には model_id を使う)。
    validateModelId(request.model_id());
    command.modelId = request.model_id();
    command.resume = request.resume();

    command.modelGraph = toValidatedModelGraph(request.model_graph());
    command.optimizer = toOptimizer(request.optimizer());
    command.loss = toLoss(request.loss());

    requirePositive(request.epoch(), "epoch");
    requirePositive(request.batch(), "batch");
    command.epochSize = request.epoch();
    command.batchSize = request.batch();
    command.saveLastEvery = request.save_last_every();
    command.lrScheduler = toLrScheduler(request.lr_scheduler());
    command.floatPrecision = toFloatPrecision(request.float_precision());
    command.snapshot = toSnapshotConfig(request);

    if (request.dataset_path().empty())
    {
        invalid("dataset_path が空です");
    }
    command.datasetPath = request.dataset_path();
    if (request.has_seed())
    {
        command.seed = request.seed().value();
    }

    try
    {
        command.device = parseComputeDevice(request.device());
    }
    catch (const std::exception &e)
    {
        invalid(std::string("device が不正です: ") + e.what());
    }

    if (!request.has_data_spec())
    {
        invalid("data_spec が指定されていません");
    }
    command.dataSpec = toDataSpec(request.data_spec());

    return command;
}

ModelGraphCheckRequest toModelGraphCheckRequest(const training::v1::ValidateModelGraphRequest &request)
{
    ModelGraphCheckRequest result;
    result.graph = toModelGraph(request.model_graph());
    if (!request.has_data_spec())
    {
        invalid("data_spec が指定されていません");
    }
    result.dataSpec = toDataSpec(request.data_spec());
    result.datasetPath = request.dataset_path();
    return result;
}

DatasetClassesRequest toDatasetClassesRequest(const training::v1::ListDatasetClassesRequest &request)
{
    if (!request.has_annotation())
    {
        invalid("annotation が指定されていません");
    }
    DatasetClassesRequest result;
    result.annotation = toAnnotation(request.annotation());
    result.datasetPath = request.dataset_path();
    return result;
}

void fillValidateModelGraphResponse(const std::vector<GraphValidationError> &errors,
                                    training::v1::ValidateModelGraphResponse &response)
{
    for (const GraphValidationError &error : errors)
    {
        training::v1::GraphViolation *violation = response.add_violations();
        if (error.nodeIndex.has_value())
        {
            violation->mutable_node_index()->set_value(static_cast<uint32_t>(*error.nodeIndex));
        }
        if (error.inputIndex.has_value())
        {
            violation->mutable_input_index()->set_value(static_cast<uint32_t>(*error.inputIndex));
        }
        if (error.outputIndex.has_value())
        {
            violation->mutable_output_index()->set_value(static_cast<uint32_t>(*error.outputIndex));
        }
        // ノードのポート単位の問題は、添字だけではどのポートか分からないので名前を前に付ける。
        // 例: 必須の入力ポートが未接続(port = 入力ポート)、モデルの出力の形が合わない(port = 出力ポート)。
        // 入力の接続(inputIndex あり)と outputs の問題は、添字で場所が決まり、メッセージにもポート名が入っている。
        if (!error.port.empty() && !error.inputIndex.has_value() && !error.outputIndex.has_value() &&
            error.nodeIndex.has_value())
        {
            violation->set_message("ポート '" + error.port + "': " + error.message);
        }
        else
        {
            violation->set_message(error.message);
        }
    }
}

training::v1::TrainingStatus toProtoTrainingStatus(TrainingStatus status)
{
    switch (status)
    {
    case TrainingStatus::Idle:
        return training::v1::TRAINING_STATUS_IDLE;
    case TrainingStatus::Running:
        return training::v1::TRAINING_STATUS_RUNNING;
    case TrainingStatus::Completed:
        return training::v1::TRAINING_STATUS_COMPLETED;
    case TrainingStatus::Failed:
        return training::v1::TRAINING_STATUS_FAILED;
    case TrainingStatus::Stopped:
        return training::v1::TRAINING_STATUS_STOPPED;
    }
    return training::v1::TRAINING_STATUS_UNSPECIFIED;
}

void fillStreamProgressResponse(const TrainingProcessSnapshot &snapshot, training::v1::StreamProgressResponse &response)
{
    response.set_status(toProtoTrainingStatus(snapshot.status));
    response.set_error_message(snapshot.errorMessage);

    if (!snapshot.hasEpochReport)
    {
        response.set_epoch(0); // 1 エポックも終わっていない
        return;
    }

    const EpochReport &report = snapshot.latest;
    response.set_epoch(report.epoch + 1u);
    response.set_train_loss(report.trainLoss);
    response.set_val_loss(report.validation.loss);
    response.set_epoch_elapsed_ms(report.epochElapsedMs);
    response.set_total_elapsed_ms(report.totalElapsedMs);
    response.set_learning_rate(report.learningRate);
    fillMetrics(report.validation.taskMetrics, response);
    if (report.modelStats.has_value())
    {
        fillModelStats(*report.modelStats, *response.mutable_model_stats());
    }
    for (const SnapshotRecord &record : report.snapshots)
    {
        training::v1::WeightSnapshot *snapshot = response.add_snapshots();
        snapshot->set_epoch(record.epoch);
        snapshot->set_is_init(record.isInit);
        snapshot->set_is_fixed(record.isFixed);
        snapshot->set_is_best(record.isBest);
        snapshot->set_precision(toProtoSnapshotPrecision(record.precision));
        snapshot->set_bytes(record.bytes);
    }
}
