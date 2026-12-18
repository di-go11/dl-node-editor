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
            }},
        config);
}