#include "training/infrastructure/torch_func/TorchPatchEmbeddingLayer.hpp"
#include "training/infrastructure/torch_func/ModuleTensorNames.hpp"
#include "training/infrastructure/torch_func/DeviceToTorch.hpp"

#include <torch/torch.h>

TorchPatchEmbeddingLayer::TorchPatchEmbeddingLayer(const PatchEmbeddingSpec &spec)
    : _projection(torch::nn::Conv2dOptions(spec.inChannels, spec.embedDim, spec.patchSize).stride(spec.patchSize))
{
}

std::vector<at::Tensor> TorchPatchEmbeddingLayer::forward(const std::vector<at::Tensor> &inputs)
{
    // (N, D, H/p, W/p) → (N, D, L) → (N, L, D)
    const at::Tensor embedded = _projection->forward(inputs[0]);
    return {embedded.flatten(2).transpose(1, 2)};
}

std::vector<at::Tensor> TorchPatchEmbeddingLayer::parameters() const
{
    return _projection->parameters();
}

std::vector<std::string> TorchPatchEmbeddingLayer::parameterNames() const
{
    return training::infrastructure::torch_func::parameterNamesOf(*_projection);
}

void TorchPatchEmbeddingLayer::setTrain(bool trainingMode)
{
    _projection->train(trainingMode);
}

void TorchPatchEmbeddingLayer::to(const ComputeDevice &device)
{
    _projection->to(training::infrastructure::torch_func::deviceToTorch(device));
}
