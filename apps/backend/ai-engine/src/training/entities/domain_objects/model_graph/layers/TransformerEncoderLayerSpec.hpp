#pragma once

#include "ActivationType.hpp"

#include <cstdint>

// Transformer の encoder 1 ブロック。形は変わらない。
//   norm_first = true (pre-norm。ViT): x = x + Dropout(SelfAttention(LayerNorm(x)))
//                                      x = x + Dropout(FFN(LayerNorm(x)))
//   norm_first = false(post-norm。原論文): x = LayerNorm(x + Dropout(SelfAttention(x)))
//                                         x = LayerNorm(x + Dropout(FFN(x)))
//   FFN(x) = Linear(Dropout(活性化(Linear(x))))   (embed_dim → feedforward_dim → embed_dim)
//
// LayerNorm の eps は PyTorch の既定値 1e-5 に固定している。
// embed_dim は num_heads で割り切れること。活性化関数は ReLU か GELU。
struct TransformerEncoderLayerSpec
{
    int64_t embedDim = 1;
    int64_t numHeads = 1;
    int64_t feedforwardDim = 1;
    double dropout = 0.1;
    ActivationType activationType = ActivationType::GELU;
    bool normFirst = true;
};
