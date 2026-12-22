#pragma once

enum class PositionalEncodingType
{
    Learned,    // 学習するパラメータ (1, L, D) を足す(ViT)
    Sinusoidal, // sin / cos の固定値を足す(Transformer の原論文)。学習するパラメータを持たない
};
