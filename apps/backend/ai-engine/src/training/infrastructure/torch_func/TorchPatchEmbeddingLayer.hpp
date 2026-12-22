#pragma once

#include "training/adapters/interfaces/ILayer.hpp"
#include "training/entities/domain_objects/model_graph/layers/PatchEmbeddingSpec.hpp"

#include <torch/nn/modules/conv.h>
#include <vector>

// 特徴マップ (N, C, H, W) → トークン列 (N, L, D)。
// kernel = stride = patch_size の Conv2d で各パッチを埋め込み、(N, D, H/p, W/p) を行優先に並べる。
class TorchPatchEmbeddingLayer : public ILayer
{
public:
    explicit TorchPatchEmbeddingLayer(const PatchEmbeddingSpec &spec);

    std::vector<at::Tensor> forward(const std::vector<at::Tensor> &inputs) override;
    std::vector<at::Tensor> parameters() const override;
    std::vector<std::string> parameterNames() const override;
    void setTrain(bool trainingMode) override;
    void to(const ComputeDevice &device) override;

private:
    torch::nn::Conv2d _projection;
};
