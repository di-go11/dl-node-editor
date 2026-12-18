#include "training/infrastructure/torch_func/CudaCapabilityProvider.hpp"
#include "training/infrastructure/torch_func/precision/BF16Support.hpp"
#include <torch/torch.h>

CapabilitySnapshot CudaCapabilityProvider::snapshot() const
{
    using training::infrastructure::torch_func::isBf16Supported;

    CapabilitySnapshot snap;
    snap.cudaAvailable = torch::cuda::is_available();

    // CPUは常に使える前提で1件入れる。CPU は bf16 非対応として扱う。

    snap.devices.push_back(DeviceSnapshot{"cpu", ComputeDeviceType::Cpu, 0, false});
    const auto count = static_cast<int64_t>(torch::cuda::device_count());

    if (snap.cudaAvailable)
    {
        for (int64_t i = 0; i < count; i++)
        {
            const ComputeDevice device{ComputeDeviceType::Cuda, static_cast<int>(i)};
            snap.devices.push_back(
                DeviceSnapshot{"cuda:" + std::to_string(i), ComputeDeviceType::Cuda, static_cast<int>(i), isBf16Supported(device)});
        }
    }
    return snap;
}