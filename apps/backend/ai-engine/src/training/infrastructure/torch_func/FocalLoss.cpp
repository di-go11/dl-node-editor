#include "training/infrastructure/torch_func/FocalLoss.hpp"

#include <torch/torch.h>

#include <stdexcept>
#include <string>
#include <utility>

FocalLoss::FocalLoss(const int numClasses, const double gamma, const double alpha, const int64_t ignoreIndex,
                     std::vector<double> classAlpha)
    : _numClasses(numClasses), _gamma(gamma), _alpha(alpha), _ignoreIndex(ignoreIndex), _classAlpha(std::move(classAlpha))
{
    if (!_classAlpha.empty() && _classAlpha.size() != static_cast<size_t>(numClasses))
    {
        throw std::invalid_argument("FocalLoss: class_alpha の数(" + std::to_string(_classAlpha.size()) +
                                    ")が、クラス数(" + std::to_string(numClasses) + ")と一致しません");
    }
}

void FocalLoss::lossOut(const at::Tensor &predicted, const at::Tensor &target, at::Tensor &output)
{
    at::Tensor validMask = (target != _ignoreIndex); // [N,H,W] bool

    at::Tensor safeTarget = target.clone();
    safeTarget.masked_fill_(~validMask, 0);

    namespace F = torch::nn::functional;

    at::Tensor oneHot = F::one_hot(safeTarget, _numClasses).permute({0, 3, 1, 2}).to(predicted.dtype());
    at::Tensor pt = (predicted * oneHot).sum(1); // [N,H,W] — クラス方向を潰して正解クラスの確率だけ残す

    pt = pt.clamp_min(1e-8);

    at::Tensor focalWeight = (1.0 - pt).pow(_gamma);
    at::Tensor perPixelLoss;
    if (_classAlpha.empty())
    {
        perPixelLoss = -_alpha * focalWeight * torch::log(pt);
    }
    else
    {
        // 画素ごとに、正解のクラスの α を引く([N,H,W])
        const at::Tensor alphaPerPixel =
            torch::tensor(_classAlpha, torch::kFloat64).to(pt.options()).index({safeTarget});
        perPixelLoss = -alphaPerPixel * focalWeight * torch::log(pt);
    }

    at::Tensor maskedLoss = perPixelLoss * validMask.to(perPixelLoss.dtype());
    output = maskedLoss.sum() / validMask.sum().to(maskedLoss.dtype()).clamp_min(1.0);
}
