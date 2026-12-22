#include "training/infrastructure/torch_func/TorchLayerNormLayer.hpp"
#include "training/infrastructure/torch_func/ModuleTensorNames.hpp"
#include "training/infrastructure/torch_func/DeviceToTorch.hpp"

#include <torch/torch.h>

TorchLayerNormLayer::TorchLayerNormLayer(const LayerNormSpec &spec)
    : _module(torch::nn::LayerNormOptions({spec.numFeatures}).eps(spec.eps))
{
}

std::vector<at::Tensor> TorchLayerNormLayer::forward(const std::vector<at::Tensor> &inputs)
{
    const at::Tensor &x = inputs[0];
    if (x.dim() == 4)
    {
        // 特徴マップ: (N, C, H, W) → (N, H, W, C) で C を正規化 → (N, C, H, W)
        return {_module->forward(x.permute({0, 2, 3, 1})).permute({0, 3, 1, 2})};
    }
    return {_module->forward(x)};
}

std::vector<at::Tensor> TorchLayerNormLayer::parameters() const
{
    return _module->parameters();
}

std::vector<std::string> TorchLayerNormLayer::parameterNames() const
{
    return training::infrastructure::torch_func::parameterNamesOf(*_module);
}

void TorchLayerNormLayer::setTrain(bool trainingMode)
{
    _module->train(trainingMode);
}

void TorchLayerNormLayer::to(const ComputeDevice &device)
{
    _module->to(training::infrastructure::torch_func::deviceToTorch(device));
}
