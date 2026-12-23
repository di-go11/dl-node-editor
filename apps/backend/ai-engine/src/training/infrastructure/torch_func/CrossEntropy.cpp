#include "training/infrastructure/torch_func/CrossEntropy.hpp"

#include <torch/torch.h>

#include <stdexcept>
#include <string>
#include <utility>

CrossEntropy::CrossEntropy(const int64_t ignoreIndex, std::vector<double> classWeights)
    : _ignoreIndex(ignoreIndex), _classWeights(std::move(classWeights))
{
}

void CrossEntropy::lossOut(const torch::Tensor &predicted, const torch::Tensor &target, torch::Tensor &output)
{
    namespace F = torch::nn::functional;
    if (_classWeights.empty())
    {
        output = F::cross_entropy(
            predicted, target, F::CrossEntropyFuncOptions().ignore_index(_ignoreIndex));
        return;
    }

    if (predicted.size(1) != static_cast<int64_t>(_classWeights.size()))
    {
        throw std::invalid_argument("CrossEntropy: class_weights の数(" + std::to_string(_classWeights.size()) +
                                    ")が、予測のクラス数(" + std::to_string(predicted.size(1)) + ")と一致しません");
    }

    const torch::Tensor weight = torch::tensor(_classWeights, torch::kFloat64).to(predicted.options());

    // reduction=mean にすると、バッチの画素がすべて重み 0 のクラス(背景だけの画像など)のときに 0 / 0 = NaN になる。
    // 画素ごとの値(重み済み)を足して、重みの合計で割る。重みの合計が 0 なら分子も 0 なので、損失は 0 になる。
    const torch::Tensor perPixel = F::cross_entropy(
        predicted, target,
        F::CrossEntropyFuncOptions().weight(weight).ignore_index(_ignoreIndex).reduction(torch::kNone)); // [N,H,W]

    const torch::Tensor validMask = (target != _ignoreIndex);
    const torch::Tensor safeTarget = target.masked_fill(~validMask, 0);
    const torch::Tensor weightSum =
        (weight.index({safeTarget}) * validMask.to(weight.dtype())).sum().to(perPixel.dtype());

    output = perPixel.sum() / weightSum.clamp_min(1e-12);
}
