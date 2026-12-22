#pragma once

#include "training/adapters/interfaces/ILayer.hpp"
#include "training/entities/domain_objects/model_graph/layers/LayerNormSpec.hpp"

#include <torch/nn/modules/normalization.h>
#include <vector>

// Layer Normalization。
//   トークン列 (N, L, D)    : 最後の次元 D で正規化する
//   特徴マップ (N, C, H, W) : (N, H, W, C) に並べ替えて画素ごとに C で正規化し、元の並びに戻す
class TorchLayerNormLayer : public ILayer
{
public:
    explicit TorchLayerNormLayer(const LayerNormSpec &spec);

    std::vector<at::Tensor> forward(const std::vector<at::Tensor> &inputs) override;
    std::vector<at::Tensor> parameters() const override;
    std::vector<std::string> parameterNames() const override;
    void setTrain(bool trainingMode) override;
    void to(const ComputeDevice &device) override;

private:
    torch::nn::LayerNorm _module;
};
