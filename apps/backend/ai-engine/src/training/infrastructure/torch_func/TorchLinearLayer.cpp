#include "training/infrastructure/torch_func/TorchLinearLayer.hpp"
#include "training/infrastructure/torch_func/ModuleTensorNames.hpp"
#include "training/infrastructure/torch_func/DeviceToTorch.hpp"

TorchLinearLayer::TorchLinearLayer(const LinearSpec &params) : _module(torch::nn::LinearOptions(params.inFeatures, params.outFeatures).bias(params.bias)) {}

std::vector<at::Tensor> TorchLinearLayer::forward(const std::vector<at::Tensor> &inputs)
{
    return {_module->forward(inputs[0])};
}

std::vector<at::Tensor> TorchLinearLayer::parameters() const
{
    return _module->parameters();
}

std::vector<std::string> TorchLinearLayer::parameterNames() const
{
    return training::infrastructure::torch_func::parameterNamesOf(*_module);
}

void TorchLinearLayer::setTrain(bool trainingMode)
{
    _module->train(trainingMode);
}

void TorchLinearLayer::to(const ComputeDevice &device)
{
    _module->to(training::infrastructure::torch_func::deviceToTorch(device));
}