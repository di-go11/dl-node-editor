#include "training/infrastructure/torch_func/TorchBatchNormLayer.hpp"
#include "training/infrastructure/torch_func/DeviceToTorch.hpp"
#include "training/infrastructure/torch_func/ModuleTensorNames.hpp"

TorchBatchNormLayer::TorchBatchNormLayer(const BatchNormSpec &params) : _module(torch::nn::BatchNormOptions(params.numFeatures).eps(params.eps).momentum(params.momentum)) {}

std::vector<at::Tensor> TorchBatchNormLayer::forward(const std::vector<at::Tensor> &inputs)
{
    return {_module->forward(inputs[0])};
}

std::vector<at::Tensor> TorchBatchNormLayer::parameters() const
{
    return _module->parameters();
}

std::vector<at::Tensor> TorchBatchNormLayer::buffers() const
{
    return _module->buffers();
}

std::vector<std::string> TorchBatchNormLayer::parameterNames() const
{
    return training::infrastructure::torch_func::parameterNamesOf(*_module);
}

std::vector<std::string> TorchBatchNormLayer::bufferNames() const
{
    return training::infrastructure::torch_func::bufferNamesOf(*_module);
}

void TorchBatchNormLayer::setTrain(bool trainingMode)
{
    _module->train(trainingMode);
}

void TorchBatchNormLayer::to(const ComputeDevice &device)
{
    // running_mean / running_var などの buffer も含めて移動する
    _module->to(training::infrastructure::torch_func::deviceToTorch(device));
}