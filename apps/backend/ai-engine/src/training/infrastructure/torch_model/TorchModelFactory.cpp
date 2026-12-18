#include "training/infrastructure/torch_model/TorchModelFactory.hpp"

#include "training/infrastructure/torch_model/TorchModel.hpp"

std::shared_ptr<IModel> TorchModelFactory::create(const ValidatedModelGraph &graph, const ComputeDevice &device, const FloatPrecision &precision)
{
    return std::make_shared<TorchModel>(graph, _builder, device, precision);
}
