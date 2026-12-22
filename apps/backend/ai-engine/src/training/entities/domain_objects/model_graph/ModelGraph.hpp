#pragma once

#include "training/entities/domain_objects/model_graph/dag/GraphNode.hpp"
#include <vector>

struct ModelGraph
{
    std::vector<GraphNode> nodes;
    std::vector<PortRef> outputs;
};