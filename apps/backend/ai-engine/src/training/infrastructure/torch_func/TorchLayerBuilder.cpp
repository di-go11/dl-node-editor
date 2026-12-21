#include "training/infrastructure/torch_func/TorchLayerBuilder.hpp"
#include "training/adapters/interfaces/ILayer.hpp"

// 各Specに対応する具象Layerのヘッダをinclude
#include "training/infrastructure/torch_func/TorchConv2DLayer.hpp"
#include "training/infrastructure/torch_func/TorchPoolingLayer.hpp"
#include "training/infrastructure/torch_func/TorchBatchNormLayer.hpp"
#include "training/infrastructure/torch_func/TorchLinearLayer.hpp"
#include "training/infrastructure/torch_func/TorchActivationLayer.hpp"
#include "training/infrastructure/torch_func/TorchIndexPoolingLayer.hpp"
#include "training/infrastructure/torch_func/TorchUnpoolingLayer.hpp"
#include "training/infrastructure/torch_func/TorchUpsampleLayer.hpp"
#include "training/infrastructure/torch_func/TorchAddLayer.hpp"
#include "training/infrastructure/torch_func/TorchConcatLayer.hpp"
#include "training/infrastructure/torch_func/TorchPatchEmbeddingLayer.hpp"
#include "training/infrastructure/torch_func/TorchTokensToFeatureMapLayer.hpp"
#include "training/infrastructure/torch_func/TorchPositionalEncodingLayer.hpp"
#include "training/infrastructure/torch_func/TorchLayerNormLayer.hpp"
#include "training/infrastructure/torch_func/TorchSelfAttentionLayer.hpp"
#include "training/infrastructure/torch_func/TorchMultiHeadAttentionLayer.hpp"
#include "training/infrastructure/torch_func/TorchTransformerEncoderLayer.hpp"

#include "training/entities/utils/Overloaded.hpp"

#include <variant>

TorchLayerBuilder::TorchLayerBuilder() {}

std::shared_ptr<ILayer> TorchLayerBuilder::build(const NodeSpec &config)
{
    return std::visit(
        Overloaded{
            [](const Conv2DSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchConv2DLayer>(p);
            },
            [](const PoolingSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchPoolingLayer>(p);
            },
            [](const BatchNormSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchBatchNormLayer>(p);
            },
            [](const LinearSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchLinearLayer>(p);
            },
            [](const ActivationSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchActivationLayer>(p);
            },
            [](const IndexedPoolingSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchIndexPoolingLayer>(p);
            },
            [](const UnpoolingSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchUnpoolingLayer>(p);
            },
            [](const UpsampleSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchUpsampleLayer>(p);
            },
            [](const AddSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchAddLayer>(p);
            },
            [](const ConcatSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchConcatLayer>(p);
            },
            [](const PatchEmbeddingSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchPatchEmbeddingLayer>(p);
            },
            [](const TokensToFeatureMapSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchTokensToFeatureMapLayer>(p);
            },
            [](const PositionalEncodingSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchPositionalEncodingLayer>(p);
            },
            [](const LayerNormSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchLayerNormLayer>(p);
            },
            [](const SelfAttentionSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchSelfAttentionLayer>(p);
            },
            [](const MultiHeadAttentionSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchMultiHeadAttentionLayer>(p);
            },
            [](const TransformerEncoderLayerSpec &p) -> std::shared_ptr<ILayer>
            {
                return std::make_shared<TorchTransformerEncoderLayer>(p);
            }},
        config);
}