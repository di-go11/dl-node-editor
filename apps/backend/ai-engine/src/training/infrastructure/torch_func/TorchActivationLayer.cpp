#include "training/infrastructure/torch_func/TorchActivationLayer.hpp"
#include "training/infrastructure/torch_func/ReLU.hpp"
#include "training/infrastructure/torch_func/Sigmoid.hpp"
#include "training/infrastructure/torch_func/Softmax.hpp"
#include "training/infrastructure/torch_func/Tanh.hpp"
#include "training/infrastructure/torch_func/GELU.hpp"

#include <torch/torch.h>

TorchActivationLayer::TorchActivationLayer(const ActivationSpec &params)
{
    switch (params.activationType)
    {
    case ActivationType::ReLU:
        _activation = std::make_shared<ReLU>();
        break;
    case ActivationType::Sigmoid:
        _activation = std::make_shared<Sigmoid>();
        break;
    case ActivationType::Softmax:
        _activation = std::make_shared<Softmax>(params.dim);
        break;
    case ActivationType::Tanh:
        _activation = std::make_shared<Tanh>();
        break;
    case ActivationType::GELU:
        _activation = std::make_shared<GELU>();
        break;

    default:
        break;
    }
}

std::vector<at::Tensor> TorchActivationLayer::forward(const std::vector<at::Tensor> &inputs)
{
    at::Tensor output;
    _activation->activate(inputs[0], output);
    return {output};
}

std::vector<at::Tensor> TorchActivationLayer::parameters() const
{
    return {};
}

void TorchActivationLayer::setTrain(bool /*trainingMode*/)
{
    // 活性化層は状態を持たないため train/eval の切替は不要
}

void TorchActivationLayer::to(const ComputeDevice & /*device*/)
{
    // 活性化層は学習パラメータ・buffer を持たないため device 移動は不要
    // (出力テンソルは入力と同じ device 上に生成される)
}