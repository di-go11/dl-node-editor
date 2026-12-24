#include "training/infrastructure/torch_func/TorchTransformerEncoderLayer.hpp"
#include "training/infrastructure/torch_func/ModuleTensorNames.hpp"
#include "training/infrastructure/torch_func/DeviceToTorch.hpp"
#include "training/infrastructure/torch_func/TorchMultiheadAttentionCall.hpp"

#include <torch/torch.h>

namespace training::infrastructure::torch_func
{
    // 部品を register_module で登録する。parameters() の順番(= checkpoint の重みの順番)は登録順で決まるので、
    // 並びを変えると既存の checkpoint が読めなくなる。
    struct TransformerEncoderBlock : torch::nn::Module
    {
        explicit TransformerEncoderBlock(const TransformerEncoderLayerSpec &spec)
            : normFirst(spec.normFirst), useGelu(spec.activationType == ActivationType::GELU)
        {
            selfAttention = register_module(
                "self_attention",
                torch::nn::MultiheadAttention(
                    torch::nn::MultiheadAttentionOptions(spec.embedDim, spec.numHeads).dropout(spec.dropout)));
            linear1 = register_module("linear1", torch::nn::Linear(spec.embedDim, spec.feedforwardDim));
            linear2 = register_module("linear2", torch::nn::Linear(spec.feedforwardDim, spec.embedDim));
            norm1 = register_module("norm1", torch::nn::LayerNorm(torch::nn::LayerNormOptions({spec.embedDim}).eps(1e-5)));
            norm2 = register_module("norm2", torch::nn::LayerNorm(torch::nn::LayerNormOptions({spec.embedDim}).eps(1e-5)));
            dropout = register_module("dropout", torch::nn::Dropout(spec.dropout));   // FFN の中間
            dropout1 = register_module("dropout1", torch::nn::Dropout(spec.dropout)); // attention の出力
            dropout2 = register_module("dropout2", torch::nn::Dropout(spec.dropout)); // FFN の出力
        }

        at::Tensor attentionBlock(const at::Tensor &x)
        {
            return dropout1->forward(multiheadAttentionBatchFirst(selfAttention, x, x, x));
        }

        at::Tensor feedForwardBlock(const at::Tensor &x)
        {
            at::Tensor hidden = linear1->forward(x);
            hidden = useGelu ? torch::gelu(hidden) : torch::relu(hidden);
            return dropout2->forward(linear2->forward(dropout->forward(hidden)));
        }

        at::Tensor forward(at::Tensor x)
        {
            if (normFirst)
            {
                x = x + attentionBlock(norm1->forward(x));
                x = x + feedForwardBlock(norm2->forward(x));
            }
            else
            {
                x = norm1->forward(x + attentionBlock(x));
                x = norm2->forward(x + feedForwardBlock(x));
            }
            return x;
        }

        bool normFirst;
        bool useGelu;
        torch::nn::MultiheadAttention selfAttention{nullptr};
        torch::nn::Linear linear1{nullptr};
        torch::nn::Linear linear2{nullptr};
        torch::nn::LayerNorm norm1{nullptr};
        torch::nn::LayerNorm norm2{nullptr};
        torch::nn::Dropout dropout{nullptr};
        torch::nn::Dropout dropout1{nullptr};
        torch::nn::Dropout dropout2{nullptr};
    };
}

using training::infrastructure::torch_func::TransformerEncoderBlock;

TorchTransformerEncoderLayer::TorchTransformerEncoderLayer(const TransformerEncoderLayerSpec &spec)
    : _block(std::make_shared<TransformerEncoderBlock>(spec))
{
}

std::vector<at::Tensor> TorchTransformerEncoderLayer::forward(const std::vector<at::Tensor> &inputs)
{
    return {_block->forward(inputs[0])};
}

std::vector<at::Tensor> TorchTransformerEncoderLayer::parameters() const
{
    return _block->parameters();
}

std::vector<std::string> TorchTransformerEncoderLayer::parameterNames() const
{
    return training::infrastructure::torch_func::parameterNamesOf(*_block);
}

void TorchTransformerEncoderLayer::setTrain(bool trainingMode)
{
    _block->train(trainingMode); // 子の Dropout / MultiheadAttention にも伝わる
}

void TorchTransformerEncoderLayer::to(const ComputeDevice &device)
{
    _block->to(training::infrastructure::torch_func::deviceToTorch(device));
}
