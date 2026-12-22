#pragma once

#include <cstdint>

// トークン列 (N, L, D) を特徴マップ (N, D, height, width) に並べ直す(Transformer の後に Conv 系へ戻すとき)。
// トークンは行優先(PatchEmbedding と同じ並び)で格子に置く。height × width = L であること。
//
// トークン列の形状からは縦横が決まらないので、パラメータで指定する。
// 画像は学習でも推論でも data_spec の大きさにリサイズしてから入るので、大きさは変わらない。
// 学習するパラメータは持たない。
struct TokensToFeatureMapSpec
{
    int64_t height = 1;
    int64_t width = 1;
};
