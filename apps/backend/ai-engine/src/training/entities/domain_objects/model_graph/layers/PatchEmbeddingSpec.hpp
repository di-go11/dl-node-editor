#pragma once

#include <cstdint>

// 特徴マップ (N, C, H, W) をパッチに分けて、トークン列 (N, L, D) にする(ViT の入口)。
// patch_size × patch_size の窓を重ならないように動かす畳み込み(kernel = stride = patch_size)で
// 各パッチを embed_dim 次元に埋め込み、L = (H / patch_size) × (W / patch_size) 個のトークンに並べる。
// トークンの並びは行優先(左上から右へ、次の行へ)。TokensToFeatureMap で同じ並びのまま元に戻せる。
//
// H と W は patch_size で割り切れること(割り切れないと端が捨てられ、格子に戻せなくなる)。
struct PatchEmbeddingSpec
{
    int64_t inChannels = 1;
    int64_t embedDim = 1; // D
    int64_t patchSize = 1; // 1 なら画素ごとに 1 トークン(CNN の特徴マップをそのままトークン列にする)
};
