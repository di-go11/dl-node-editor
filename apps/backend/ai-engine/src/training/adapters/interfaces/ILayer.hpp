#pragma once

#include "training/entities/domain_objects/ComputeDevice.hpp"

#include <string>
#include <vector>

namespace at
{
    class Tensor;
}

class ILayer
{
public:
    virtual ~ILayer() = default;
    virtual std::vector<at::Tensor> forward(const std::vector<at::Tensor> &inputs) = 0;
    virtual std::vector<at::Tensor> parameters() const = 0;

    // 学習で更新されるが勾配を持たない状態(BatchNorm の running_mean など)。checkpoint に保存する。
    // 持たない層は空を返す(既定。ILayer.cpp)。
    virtual std::vector<at::Tensor> buffers() const;

    // parameters() / buffers() と同じ順の名前(libtorch のモジュールの名前。weight / bias / running_mean など)。
    // 層ごとの統計の記録に使う。既定は param_<i> / buffer_<i>(ILayer.cpp)。
    virtual std::vector<std::string> parameterNames() const;
    virtual std::vector<std::string> bufferNames() const;

    virtual void setTrain(bool trainingMode) = 0;

    // 層の内部パラメータ・バッファを指定 device 上へ移動する。
    virtual void to(const ComputeDevice &device) = 0;
};
