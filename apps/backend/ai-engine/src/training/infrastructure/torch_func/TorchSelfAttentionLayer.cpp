#include "training/infrastructure/torch_func/TorchSelfAttentionLayer.hpp"
#include "training/infrastructure/torch_func/ModuleTensorNames.hpp"
#include "training/infrastructure/torch_func/DeviceToTorch.hpp"
#include "training/infrastructure/torch_func/TorchMultiheadAttentionCall.hpp"

#include <torch/torch.h>

using training::infrastructure::torch_func::multiheadAttentionBatchFirst;

TorchSelfAttentionLayer::TorchSelfAttentionLayer(const SelfAttentionSpec &spec)
    : _attention(torch::nn::MultiheadAttentionOptions(spec.embedDim, spec.numHeads).dropout(spec.dropout).bias(spec.bias))
{
}

std::vector<at::Tensor> TorchSelfAttentionLayer::forward(const std::vector<at::Tensor> &inputs)
{
    const at::Tensor &x = inputs[0];
    return {multiheadAttentionBatchFirst(_attention, x, x, x)};
}

std::vector<at::Tensor> TorchSelfAttentionLayer::parameters() const
{
    return _attention->parameters();
}

std::vector<std::string> TorchSelfAttentionLayer::parameterNames() const
{
    return training::infrastructure::torch_func::parameterNamesOf(*_attention);
}

void TorchSelfAttentionLayer::setTrain(bool trainingMode)
{
    _attention->train(trainingMode); // dropout の切り替え
}

void TorchSelfAttentionLayer::to(const ComputeDevice &device)
{
    _attention->to(training::infrastructure::torch_func::deviceToTorch(device));
}
