#pragma once

#include "training/adapters/interfaces/ILoss.hpp"

#include <cstdint>
#include <vector>

class DiceLoss : public ILoss
{
public:
    // excludedClasses: Dice の平均から外すクラス ID。空なら全クラスを平均する。
    //   背景のように画素の大半を占め、すぐ 1 に近づくクラスが平均を押し上げるのを防ぐ。
    DiceLoss(const int numClasses, const int64_t ignoreIndex = 255, std::vector<uint32_t> excludedClasses = {});
    void lossOut(const at::Tensor &predicted, const at::Tensor &target, at::Tensor &output) override;

private:
    int _numClasses;
    int64_t _ignoreIndex;
    // 平均に入れるクラス ID(excludedClasses を除いたもの)
    std::vector<int64_t> _includedClasses;
};
