#include "training/infrastructure/torch_func/TorchTokensToFeatureMapLayer.hpp"

#include <torch/torch.h>

TorchTokensToFeatureMapLayer::TorchTokensToFeatureMapLayer(const TokensToFeatureMapSpec &spec)
    : _height(spec.height), _width(spec.width)
{
}

std::vector<at::Tensor> TorchTokensToFeatureMapLayer::forward(const std::vector<at::Tensor> &inputs)
{
    const at::Tensor &x = inputs[0]; // (N, L, D)
    // (N, L, D) → (N, D, L) → (N, D, height, width)
    return {x.transpose(1, 2).reshape({x.size(0), x.size(2), _height, _width})};
}

std::vector<at::Tensor> TorchTokensToFeatureMapLayer::parameters() const
{
    return {};
}

void TorchTokensToFeatureMapLayer::setTrain(bool)
{
}

void TorchTokensToFeatureMapLayer::to(const ComputeDevice &)
{
}
