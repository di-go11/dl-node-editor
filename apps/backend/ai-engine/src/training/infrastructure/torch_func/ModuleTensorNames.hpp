#pragma once

#include <torch/nn/module.h>

#include <string>
#include <vector>

namespace training::infrastructure::torch_func
{
    // libtorch のモジュールのパラメータ・buffer の名前(weight / bias / running_mean など)。
    // named_parameters() / named_buffers() の並びは parameters() / buffers() と同じなので、添字で対応する。
    inline std::vector<std::string> parameterNamesOf(const torch::nn::Module &module)
    {
        std::vector<std::string> names;
        for (const auto &item : module.named_parameters())
        {
            names.push_back(item.key());
        }
        return names;
    }

    inline std::vector<std::string> bufferNamesOf(const torch::nn::Module &module)
    {
        std::vector<std::string> names;
        for (const auto &item : module.named_buffers())
        {
            names.push_back(item.key());
        }
        return names;
    }
}
