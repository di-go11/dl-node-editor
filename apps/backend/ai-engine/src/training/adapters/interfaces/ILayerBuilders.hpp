#pragma once

#include "training/entities/domain_objects/model_graph/NodeSpec.hpp"
#include <memory>

class ILayer;

class ILayerBuilder
{
public:
    virtual ~ILayerBuilder() = default;
    virtual std::shared_ptr<ILayer> build(const NodeSpec &config) = 0;
};