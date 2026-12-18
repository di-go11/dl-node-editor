#pragma once

#include "training/entities/domain_objects/ComputeDevice.hpp"

#include <torch/torch.h>

namespace training::infrastructure::torch_func
{
    torch::Device deviceToTorch(const ComputeDevice &device);

    void ensureComputeDeviceAvailable(const ComputeDevice &device);
}