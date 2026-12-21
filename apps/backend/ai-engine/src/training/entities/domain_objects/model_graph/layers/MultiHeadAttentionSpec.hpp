#pragma once

#include <cstdint>

// Multi-head Attention。query と key / value を別の入力ポートにつなぐ(Cross-Attention)。
//   query (Lq, D), key (Lk, D), value (Lk, D) → y (Lq, D)
// 3 つに同じ出力をつなげば SelfAttention と同じになる。
// embed_dim は num_heads で割り切れること。
struct MultiHeadAttentionSpec
{
    int64_t embedDim = 1;
    int64_t numHeads = 1;
    double dropout = 0.0; // attention の重みにかける dropout の確率(0 以上 1 未満)
    bool bias = true;     // 入力・出力の射影にバイアスを持たせるか
};
