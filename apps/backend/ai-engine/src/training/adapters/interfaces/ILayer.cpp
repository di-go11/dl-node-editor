#include "training/adapters/interfaces/ILayer.hpp"

#include <ATen/Tensor.h>

// ILayer の既定の実装。ヘッダでは at::Tensor が前方宣言だけなので、std::vector<at::Tensor> を作る処理はここに置く。

std::vector<at::Tensor> ILayer::buffers() const
{
    return {};
}

std::vector<std::string> ILayer::parameterNames() const
{
    std::vector<std::string> names;
    const std::size_t count = parameters().size();
    names.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        names.push_back("param_" + std::to_string(i));
    }
    return names;
}

std::vector<std::string> ILayer::bufferNames() const
{
    std::vector<std::string> names;
    const std::size_t count = buffers().size();
    names.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
    {
        names.push_back("buffer_" + std::to_string(i));
    }
    return names;
}
