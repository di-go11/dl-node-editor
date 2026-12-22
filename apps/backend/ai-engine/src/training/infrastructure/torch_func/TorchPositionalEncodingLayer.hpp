#pragma once

#include "training/adapters/interfaces/ILayer.hpp"
#include "training/entities/domain_objects/model_graph/layers/PositionalEncodingSpec.hpp"

#include <torch/nn/module.h>

#include <ATen/core/Tensor.h>

#include <memory>
#include <vector>

// トークン列 (N, L, D) に位置の情報を足す。
//   Learned    : 学習するパラメータ (1, L, D) を足す(初期値は平均 0、標準偏差 0.02 の正規分布。ViT と同じ)
//   Sinusoidal : sin / cos の固定値を forward のたびに作って足す。パラメータもバッファも持たない
//                (checkpoint は parameters() だけを保存するので、固定値は保存しない)
class TorchPositionalEncodingLayer : public ILayer
{
public:
    explicit TorchPositionalEncodingLayer(const PositionalEncodingSpec &spec);

    std::vector<at::Tensor> forward(const std::vector<at::Tensor> &inputs) override;
    std::vector<at::Tensor> parameters() const override;
    std::vector<std::string> parameterNames() const override;
    void setTrain(bool trainingMode) override;
    void to(const ComputeDevice &device) override;

private:
    PositionalEncodingType _type;
    // Learned のときだけ、パラメータ "embedding" (1, L, D) を持つ。
    // Module に登録しておくと、to() で device を移しても、optimizer や checkpoint が持つ参照が同じテンソルを指し続ける。
    std::shared_ptr<torch::nn::Module> _module;
    at::Tensor _embedding; // Learned のときの "embedding"。Sinusoidal では未定義のまま
};
