#pragma once

#include <cstdint>

// Layer Normalization。形は変わらない。
//   トークン列 (N, L, D)     : トークンごとに D 方向で正規化する。num_features = D
//   特徴マップ (N, C, H, W)  : 画素ごとに C 方向で正規化する(ConvNeXt と同じ)。num_features = C
// 学習するパラメータ(スケール・シフト)を num_features 個ずつ持つ。
struct LayerNormSpec
{
    int64_t numFeatures = 1;
    double eps = 1e-5;
};
