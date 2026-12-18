#pragma once

#include "training/entities/domain_objects/ComputeDevice.hpp"
#include "training/entities/domain_objects/FloatPrecision.hpp"

namespace training::infrastructure::torch_func
{
    // device で bf16 の計算ができるか。CPU は false、CUDA は compute capability 8.0 以上(Ampere 以降)なら true。
    // GetCapabilities(GUI に出す bf16_supported)と、学習開始前の検証の両方がこれを使う。
    // 判定を一か所にまとめて、「GUI では選べるのに学習開始で弾かれる」という食い違いを防ぐため。
    bool isBf16Supported(const ComputeDevice &device);

    // precision を device で使えなければ std::runtime_error。FP32 はどのデバイスでも通る。
    void ensureFloatPrecisionSupported(const ComputeDevice &device, FloatPrecision precision);
}
