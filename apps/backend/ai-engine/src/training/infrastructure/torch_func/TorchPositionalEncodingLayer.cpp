#include "training/infrastructure/torch_func/TorchPositionalEncodingLayer.hpp"
#include "training/infrastructure/torch_func/ModuleTensorNames.hpp"
#include "training/infrastructure/torch_func/DeviceToTorch.hpp"

#include <torch/torch.h>

#include <cmath>

namespace
{
    // Transformer の原論文の位置エンコーディング (L, D)。
    //   PE(pos, 2i)   = sin(pos / 10000^(2i/D))
    //   PE(pos, 2i+1) = cos(pos / 10000^(2i/D))
    // D が奇数でも使えるように、cos の側は列の数に合わせて切り詰める。
    at::Tensor sinusoidalTable(int64_t length, int64_t dim, const at::TensorOptions &options)
    {
        const at::Tensor position = torch::arange(length, options).unsqueeze(1);                       // (L, 1)
        const at::Tensor divTerm = torch::exp(torch::arange(0, dim, 2, options) * (-std::log(10000.0) / dim)); // (ceil(D/2))
        at::Tensor table = torch::zeros({length, dim}, options);
        const at::Tensor angles = position * divTerm; // (L, ceil(D/2))
        table.index_put_({torch::indexing::Slice(), torch::indexing::Slice(0, torch::indexing::None, 2)}, torch::sin(angles));
        const int64_t oddCount = dim / 2;
        table.index_put_({torch::indexing::Slice(), torch::indexing::Slice(1, torch::indexing::None, 2)},
                         torch::cos(angles.index({torch::indexing::Slice(), torch::indexing::Slice(0, oddCount)})));
        return table;
    }
}

TorchPositionalEncodingLayer::TorchPositionalEncodingLayer(const PositionalEncodingSpec &spec)
    : _type(spec.encodingType), _module(std::make_shared<torch::nn::Module>())
{
    if (_type == PositionalEncodingType::Learned)
    {
        _embedding = _module->register_parameter("embedding", torch::randn({1, spec.numTokens, spec.embedDim}) * 0.02);
    }
}

std::vector<at::Tensor> TorchPositionalEncodingLayer::forward(const std::vector<at::Tensor> &inputs)
{
    const at::Tensor &x = inputs[0]; // (N, L, D)
    if (_type == PositionalEncodingType::Learned)
    {
        return {x + _embedding};
    }

    // 計算は fp32 で行い、足す直前に入力の型(bf16 の autocast 中なら bf16)にそろえる。
    const at::Tensor table = sinusoidalTable(x.size(1), x.size(2), x.options().dtype(torch::kFloat32));
    return {x + table.to(x.scalar_type()).unsqueeze(0)};
}

std::vector<at::Tensor> TorchPositionalEncodingLayer::parameters() const
{
    return _module->parameters();
}

std::vector<std::string> TorchPositionalEncodingLayer::parameterNames() const
{
    return training::infrastructure::torch_func::parameterNamesOf(*_module);
}

void TorchPositionalEncodingLayer::setTrain(bool trainingMode)
{
    _module->train(trainingMode);
}

void TorchPositionalEncodingLayer::to(const ComputeDevice &device)
{
    _module->to(training::infrastructure::torch_func::deviceToTorch(device));
}
