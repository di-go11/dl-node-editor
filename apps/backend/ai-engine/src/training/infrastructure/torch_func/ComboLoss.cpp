#include "training/infrastructure/torch_func/ComboLoss.hpp"

#include <torch/torch.h>

#include <utility>

ComboLoss::ComboLoss(const int numClasses, const double alpha, const int64_t ignoreIndex,
                     std::vector<uint32_t> excludedClasses)
    : _alpha(alpha),
      _dice(numClasses, ignoreIndex, std::move(excludedClasses)),
      _crossEntropy(numClasses, /*gamma=*/0.0, /*alpha=*/1.0, ignoreIndex)
{
}

void ComboLoss::lossOut(const at::Tensor &predicted, const at::Tensor &target, at::Tensor &output)
{
    at::Tensor diceOut;
    _dice.lossOut(predicted, target, diceOut);

    at::Tensor ceOut;
    _crossEntropy.lossOut(predicted, target, ceOut);

    output = _alpha * ceOut + (1.0 - _alpha) * diceOut;
}
