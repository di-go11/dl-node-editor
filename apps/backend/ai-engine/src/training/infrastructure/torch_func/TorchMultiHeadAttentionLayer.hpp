#pragma once

#include "training/adapters/interfaces/ILayer.hpp"
#include "training/entities/domain_objects/model_graph/layers/MultiHeadAttentionSpec.hpp"

#include <torch/nn/modules/activation.h>
#include <vector>

// Multi-head Attention。入力は query, key, value の順(NodePorts.hpp の入力ポートの順)。
class TorchMultiHeadAttentionLayer : public ILayer
{
public:
    explicit TorchMultiHeadAttentionLayer(const MultiHeadAttentionSpec &spec);

    std::vector<at::Tensor> forward(const std::vector<at::Tensor> &inputs) override;
    std::vector<at::Tensor> parameters() const override;
    std::vector<std::string> parameterNames() const override;
    void setTrain(bool trainingMode) override;
    void to(const ComputeDevice &device) override;

private:
    torch::nn::MultiheadAttention _attention;
};
