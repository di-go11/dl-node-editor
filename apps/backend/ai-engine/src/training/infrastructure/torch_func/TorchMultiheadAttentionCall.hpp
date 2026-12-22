#pragma once

#include <torch/nn/modules/activation.h>

// torch::nn::MultiheadAttention を (N, L, D) のテンソルで呼ぶ。
// C++ の API には batch_first がなく (L, N, D) で受け取るため、前後で転置する。
// attention の重みは使わないので求めない(need_weights = false。メモリと計算を減らす)。
namespace training::infrastructure::torch_func
{
    inline at::Tensor multiheadAttentionBatchFirst(torch::nn::MultiheadAttention &attention,
                                                   const at::Tensor &query, const at::Tensor &key, const at::Tensor &value)
    {
        auto result = attention->forward(query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1),
                                         /*key_padding_mask=*/{}, /*need_weights=*/false);
        return std::get<0>(result).transpose(0, 1);
    }
}
