#pragma once

#include "training/entities/domain_objects/model_graph/layers/Conv2DSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/PoolingSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/BatchNormSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/LinearSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/ActivationSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/IndexedPoolingSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/UnpoolingSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/UpsampleSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/AddSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/ConcatSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/PatchEmbeddingSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/TokensToFeatureMapSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/PositionalEncodingSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/LayerNormSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/SelfAttentionSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/MultiHeadAttentionSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/TransformerEncoderLayerSpec.hpp"

#include <variant>

// ノードの仕様(そのノードが何をするか)。GraphNode::spec に入る。
//   layers/ : すべてのノードの *Spec(Conv2D、Add、Concat など。パラメータを持たないものも含む)
// 検証・形状推論・モデルの組み立ては、variant にどの型が入っているかだけで分岐する。
//
// 種類を足すときは、必ず末尾に足す。並び順は NodeSpecFields.hpp の NodeKind と対応していて、
// NodeKind の数値は checkpoint に保存される。
using NodeSpec = std::variant<Conv2DSpec, PoolingSpec, BatchNormSpec, LinearSpec, ActivationSpec, IndexedPoolingSpec, UnpoolingSpec, UpsampleSpec, AddSpec, ConcatSpec,
                              PatchEmbeddingSpec, TokensToFeatureMapSpec, PositionalEncodingSpec, LayerNormSpec,
                              SelfAttentionSpec, MultiHeadAttentionSpec, TransformerEncoderLayerSpec>;
