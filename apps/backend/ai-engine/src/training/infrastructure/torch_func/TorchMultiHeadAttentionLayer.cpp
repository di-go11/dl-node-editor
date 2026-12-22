#include "training/infrastructure/torch_func/TorchMultiHeadAttentionLayer.hpp"
#include "training/infrastructure/torch_func/ModuleTensorNames.hpp"
#include "training/infrastructure/torch_func/DeviceToTorch.hpp"
#include "training/infrastructure/torch_func/TorchMultiheadAttentionCall.hpp"

#include <torch/torch.h>

using training::infrastructure::torch_func::multiheadAttentionBatchFirst;

TorchMultiHeadAttentionLayer::TorchMultiHeadAttentionLayer(const MultiHeadAttentionSpec &spec)
    : _attention(torch::nn::MultiheadAttentionOptions(spec.embedDim, spec.numHeads).dropout(spec.dropout).bias(spec.bias))
{
}

std::vector<at::Tensor> TorchMultiHeadAttentionLayer::forward(const std::vector<at::Tensor> &inputs)
{
    return {multiheadAttentionBatchFirst(_attention, inputs[0], inputs[1], inputs[2])};
}

std::vector<at::Tensor> TorchMultiHeadAttentionLayer::parameters() const
{
    return _attention->parameters();
}

std::vector<std::string> TorchMultiHeadAttentionLayer::parameterNames() const
{
    return training::infrastructure::torch_func::parameterNamesOf(*_attention);
}

void TorchMultiHeadAttentionLayer::setTrain(bool trainingMode)
{
    _attention->train(trainingMode); // dropout の切り替え
}

void TorchMultiHeadAttentionLayer::to(const ComputeDevice &device)
{
    _attention->to(training::infrastructure::torch_func::deviceToTorch(device));
}
