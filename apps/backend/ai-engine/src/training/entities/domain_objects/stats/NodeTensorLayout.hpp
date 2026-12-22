#pragma once

#include <cstddef>
#include <string>
#include <vector>

// モデルのノード 1 つが持つパラメータ・buffer が、IModel::parameters() / buffers() の中のどこにあるか。
// parameters()[parameterOffset .. parameterOffset + parameterNames.size()) がこのノードのパラメータ
// (buffer も同じ)。層ごとの統計の記録とスナップショットで、テンソルをノードに対応づけるのに使う。
struct NodeTensorLayout
{
    std::string nodeId;                       // graph.nodes の ID(GUI のノードと同じ)
    std::size_t parameterOffset = 0;
    std::vector<std::string> parameterNames;  // weight / bias など(libtorch のモジュールの名前)
    std::size_t bufferOffset = 0;
    std::vector<std::string> bufferNames;     // running_mean / running_var / num_batches_tracked など
};
