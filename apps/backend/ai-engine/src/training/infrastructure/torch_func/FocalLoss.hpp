#pragma once

#include "training/adapters/interfaces/ILoss.hpp"

#include <cstdint>
#include <vector>

class FocalLoss : public ILoss
{
public:
    // classAlpha: クラスごとの α(クラス ID の順)。空なら全クラスに alpha を使う。
    //   入れたときは、画素ごとに正解のクラスの α を掛け、alpha は使わない。
    FocalLoss(const int numClasses, const double gamma, const double alpha, const int64_t ignoreIndex = 255,
              std::vector<double> classAlpha = {});
    void lossOut(const at::Tensor &predicted, const at::Tensor &target, at::Tensor &output) override;

private:
    int _numClasses;
    double _gamma;
    double _alpha;
    int64_t _ignoreIndex;
    std::vector<double> _classAlpha;
};
