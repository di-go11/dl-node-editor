#include "training/infrastructure/torch_func/DiceLoss.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <stdexcept>
#include <string>

DiceLoss::DiceLoss(const int numClasses, const int64_t ignoreIndex, std::vector<uint32_t> excludedClasses)
    : _numClasses(numClasses), _ignoreIndex(ignoreIndex)
{
    for (const uint32_t id : excludedClasses)
    {
        if (id >= static_cast<uint32_t>(numClasses))
        {
            throw std::invalid_argument("DiceLoss: excluded_classes のクラス ID(" + std::to_string(id) +
                                        ")が、クラス数(" + std::to_string(numClasses) + ")の範囲外です");
        }
    }
    for (int c = 0; c < numClasses; ++c)
    {
        if (std::find(excludedClasses.begin(), excludedClasses.end(), static_cast<uint32_t>(c)) == excludedClasses.end())
        {
            _includedClasses.push_back(c);
        }
    }
    if (_includedClasses.empty())
    {
        throw std::invalid_argument("DiceLoss: excluded_classes で全部のクラスを外すことはできません");
    }
}

void DiceLoss::lossOut(const at::Tensor &predicted, const at::Tensor &target, at::Tensor &output)
{
    at::Tensor validMask = (target != _ignoreIndex); // [N,H,W] bool

    at::Tensor safeTarget = target.clone();
    safeTarget.masked_fill_(~validMask, 0);

    namespace F = torch::nn::functional;
    at::Tensor oneHot = F::one_hot(safeTarget, _numClasses).permute({0, 3, 1, 2}).to(predicted.dtype()); // [N,C,H,W]に並び替えてdtype()へ
    at::Tensor maskF = validMask.unsqueeze(1).to(predicted.dtype());                                     // [N,1,H,W](クラス方向へ伸ばす)
    at::Tensor maskedProbs = predicted * maskF;
    at::Tensor maskedOnehot = oneHot * maskF;

    constexpr double smooth = 1.0;

    at::Tensor intersection = (maskedProbs * maskedOnehot).sum({0, 2, 3});       // [C]
    at::Tensor denom = maskedProbs.sum({0, 2, 3}) + maskedOnehot.sum({0, 2, 3}); // [C]
    at::Tensor diceScore = (2.0 * intersection + smooth) / (denom + smooth);

    if (static_cast<int>(_includedClasses.size()) != _numClasses)
    {
        const at::Tensor included =
            torch::tensor(_includedClasses, torch::kInt64).to(diceScore.device());
        diceScore = diceScore.index_select(0, included);
    }

    output = 1.0 - diceScore.mean();
}
