#pragma once

// 値は checkpoint に整数で保存されるので、追加は末尾に。
enum class ActivationType
{
    ReLU,
    Sigmoid,
    Softmax,
    Tanh,
    GELU
};
