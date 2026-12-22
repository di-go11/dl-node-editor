#include "training/infrastructure/torch_func/Sigmoid.hpp"

#include <torch/torch.h>

Sigmoid::Sigmoid() {}

void Sigmoid::activate(const at::Tensor &input, at::Tensor &output)
{
    output = torch::sigmoid(input);
}
