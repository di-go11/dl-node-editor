#pragma once

#include "training/adapters/interfaces/IModelFactory.hpp"
#include "training/infrastructure/torch_func/TorchLayerBuilder.hpp"
#include "training/entities/domain_objects/FloatPrecision.hpp"

#include <memory>

// IModelFactory の libtorch 実装。TorchLayerBuilder を内包し、
// ValidatedModelGraph から TorchModel を組み立てる。
class TorchModelFactory : public IModelFactory
{
public:
    std::shared_ptr<IModel> create(const ValidatedModelGraph &graph, const ComputeDevice &device, const FloatPrecision &precision) override;

private:
    TorchLayerBuilder _builder;
};
