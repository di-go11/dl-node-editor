#include "training/infrastructure/torch_func/GELU.hpp"

#include <torch/torch.h>

GELU::GELU() {}

void GELU::activate(const at::Tensor &input, at::Tensor &output)
{
    output = torch::gelu(input);
}
