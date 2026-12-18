#include "training/infrastructure/torch_func/precision/BF16Support.hpp"

#include <ATen/cuda/CUDAContext.h>
#include <torch/torch.h>

#include <stdexcept>
#include <string>

namespace training::infrastructure::torch_func
{
    bool isBf16Supported(const ComputeDevice &device)
    {
        if (device.type != ComputeDeviceType::Cuda)
        {
            return false;
        }
        // getDeviceProperties は存在しない index で例外を投げるので、先に範囲を確かめる
        if (!torch::cuda::is_available() ||
            device.index < 0 ||
            device.index >= static_cast<int64_t>(torch::cuda::device_count()))
        {
            return false;
        }
        return at::cuda::getDeviceProperties(device.index)->major >= 8;
    }

    void ensureFloatPrecisionSupported(const ComputeDevice &device, FloatPrecision precision)
    {
        if (precision != FloatPrecision::BF16)
        {
            return;
        }
        if (device.type != ComputeDeviceType::Cuda)
        {
            throw std::runtime_error("bf16 は CUDA のデバイスでのみ使えます(device = " +
                                     computeDeviceToString(device) + ")");
        }
        if (!isBf16Supported(device))
        {
            // ensureComputeDeviceAvailable を先に呼んでいれば、ここに来るのは GPU の世代が古い場合だけ
            throw std::runtime_error("このGPU(" + std::string(at::cuda::getDeviceProperties(device.index)->name) +
                                     ", " + computeDeviceToString(device) + ")は bf16 に対応していません。" +
                                     "compute capability 8.0 以上(Ampere 以降)の GPU が必要です");
        }
    }
}
