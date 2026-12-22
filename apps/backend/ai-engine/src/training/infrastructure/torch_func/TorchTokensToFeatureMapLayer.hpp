#pragma once

#include "training/adapters/interfaces/ILayer.hpp"
#include "training/entities/domain_objects/model_graph/layers/TokensToFeatureMapSpec.hpp"

#include <cstdint>
#include <vector>

// トークン列 (N, L, D) → 特徴マップ (N, D, height, width)。PatchEmbedding と同じ行優先の並びで戻す。
// 学習するパラメータは持たない。
class TorchTokensToFeatureMapLayer : public ILayer
{
public:
    explicit TorchTokensToFeatureMapLayer(const TokensToFeatureMapSpec &spec);

    std::vector<at::Tensor> forward(const std::vector<at::Tensor> &inputs) override;
    std::vector<at::Tensor> parameters() const override;
    void setTrain(bool trainingMode) override;
    void to(const ComputeDevice &device) override;

private:
    int64_t _height;
    int64_t _width;
};
