#pragma once

#include <cstdint>

// Multi-head Self-Attention(query = key = value = 入力のトークン列)。形は変わらない。
// embed_dim は num_heads で割り切れること(1 ヘッドあたり embed_dim / num_heads 次元)。
struct SelfAttentionSpec
{
    int64_t embedDim = 1;
    int64_t numHeads = 1;
    double dropout = 0.0; // attention の重みにかける dropout の確率(0 以上 1 未満)
    bool bias = true;     // 入力・出力の射影にバイアスを持たせるか
};
