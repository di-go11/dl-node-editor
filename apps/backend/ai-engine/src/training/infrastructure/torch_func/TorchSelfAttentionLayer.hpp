#pragma once

#include "training/adapters/interfaces/ILayer.hpp"
#include "training/entities/domain_objects/model_graph/layers/SelfAttentionSpec.hpp"

#include <torch/nn/modules/activation.h>
#include <vector>

// Multi-head Self-Attention。query = key = value = x (N, L, D)。
class TorchSelfAttentionLayer : public ILayer
{
public:
    explicit TorchSelfAttentionLayer(const SelfAttentionSpec &spec);

    std::vector<at::Tensor> forward(const std::vector<at::Tensor> &inputs) override;
    std::vector<at::Tensor> parameters() const override;
    std::vector<std::string> parameterNames() const override;
    void setTrain(bool trainingMode) override;
    void to(const ComputeDevice &device) override;

private:
    torch::nn::MultiheadAttention _attention;
};
