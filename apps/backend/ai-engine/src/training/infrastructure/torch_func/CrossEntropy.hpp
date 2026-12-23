#pragma once

#include "training/adapters/interfaces/ILoss.hpp"

#include <cstdint>
#include <vector>

class CrossEntropy : public ILoss
{
public:
    // ignoreIndex: このラベル値のピクセルは損失に寄与しない(Letterbox 余白など)。
    // classWeights: クラスごとの重み(クラス ID の順)。空なら重みを付けない。
    //   平均は Σ w·loss / Σ w(PyTorch の weight と同じ)。背景の寄与を下げるのに使う。
    explicit CrossEntropy(int64_t ignoreIndex = 255, std::vector<double> classWeights = {});

    void lossOut(const at::Tensor &predicted, const at::Tensor &target, at::Tensor &output) override;

private:
    int64_t _ignoreIndex;
    std::vector<double> _classWeights;
};
