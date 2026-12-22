#pragma once

#include "training/adapters/interfaces/IActivation.hpp"

// GELU(x) = x * Φ(x)(Φ は標準正規分布の累積分布関数)。Transformer で標準の活性化関数。
class GELU : public IActivation
{
public:
    GELU();
    void activate(const at::Tensor &input, at::Tensor &output) override;
};
