#pragma once

#include "PositionalEncodingType.hpp"

#include <cstdint>

// トークン列に、各トークンの位置の情報を足す。形は変わらない。
//
// Learned    : 学習するパラメータ (1, num_tokens, embed_dim) を足す。入力の L = num_tokens、D = embed_dim であること
// Sinusoidal : sin / cos の固定値を、入力の形 (L, D) から forward のたびに作って足す。
//              パラメータにもバッファにもしない(checkpoint には何も保存されない)。
//              num_tokens は使わない(どの長さにも使える)。D = embed_dim であること
struct PositionalEncodingSpec
{
    PositionalEncodingType encodingType = PositionalEncodingType::Learned;
    int64_t numTokens = 1;
    int64_t embedDim = 1;
};
