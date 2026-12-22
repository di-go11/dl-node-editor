#pragma once

#include "training/adapters/interfaces/ILayer.hpp"
#include "training/entities/domain_objects/model_graph/layers/TransformerEncoderLayerSpec.hpp"

#include <torch/nn/module.h>

#include <memory>
#include <vector>

namespace training::infrastructure::torch_func
{
    struct TransformerEncoderBlock; // .cpp で定義する(torch::nn::Module の派生)
}

// Transformer の encoder 1 ブロック(入出力はトークン列 (N, L, D))。
//
// libtorch の torch::nn::TransformerEncoderLayer は使わない。C++ の API には batch_first と
// norm_first(pre-norm)がなく、ViT で標準の pre-norm を選べないため。
// 中身は MultiheadAttention・Linear 2 つ・LayerNorm 2 つ・Dropout で、PyTorch(Python)の
// nn.TransformerEncoderLayer と同じ計算になる(式は TransformerEncoderLayerSpec.hpp)。
class TorchTransformerEncoderLayer : public ILayer
{
public:
    explicit TorchTransformerEncoderLayer(const TransformerEncoderLayerSpec &spec);

    std::vector<at::Tensor> forward(const std::vector<at::Tensor> &inputs) override;
    std::vector<at::Tensor> parameters() const override;
    std::vector<std::string> parameterNames() const override;
    void setTrain(bool trainingMode) override;
    void to(const ComputeDevice &device) override;

private:
    std::shared_ptr<training::infrastructure::torch_func::TransformerEncoderBlock> _block;
};
