import { createNodeCatalog } from '../catalog'
import type { NodeTypeDef } from '../node-type'

import { activationType } from './activation'
import { addType } from './add'
import { batchNormType } from './batch-norm'
import { concatType } from './concat'
import { conv2dType } from './conv2d'
import { graphInputType, graphOutputType } from './graph-io'
import { indexedPoolingType } from './indexed-pooling'
import { layerNormType } from './layer-norm'
import { linearType } from './linear'
import { multiHeadAttentionType } from './multi-head-attention'
import { patchEmbeddingType } from './patch-embedding'
import { pooling2dType } from './pooling2d'
import { positionalEncodingType } from './positional-encoding'
import { selfAttentionType } from './self-attention'
import { tokensToFeatureMapType } from './tokens-to-feature-map'
import { transformerEncoderLayerType } from './transformer-encoder-layer'
import { unpoolingType } from './unpooling'
import { upsampleType } from './upsample'

export * from './activation'
export * from './add'
export * from './batch-norm'
export * from './concat'
export * from './conv2d'
export * from './graph-io'
export * from './indexed-pooling'
export * from './layer-norm'
export * from './linear'
export * from './multi-head-attention'
export * from './patch-embedding'
export * from './pooling2d'
export * from './positional-encoding'
export * from './self-attention'
export * from './tokens-to-feature-map'
export * from './transformer-encoder-layer'
export * from './unpooling'
export * from './upsample'

/**
 * MVP の既定カタログ。
 *
 * **ノードを 1 種類増やすときは、このファイルに import と 1 行を足すだけでよい。**
 * サイドバー、プロパティパネル、検証はこの配列を読んで動く汎用コードなので、
 * ほかのどこも触らずに済む(開放閉鎖原則)。
 *
 * NodePorts.hpp で「これから追加する層」となっているもの(ConvTranspose2D、
 * Flatten、TransformerDecoderLayer など)も、proto に *Spec が追加されて NODE_KINDS が
 * 増えたあとは、同じ手順で足せる。
 *
 * 並び順はサイドバーでの表示順の基準になる。カテゴリでまとめられるので
 * ここではカテゴリごとにかためて並べている。
 */
export const DEFAULT_NODE_TYPES: readonly NodeTypeDef[] = [
  conv2dType,
  pooling2dType,
  indexedPoolingType,
  batchNormType,
  layerNormType,
  activationType,
  linearType,
  upsampleType,
  unpoolingType,
  addType,
  concatType,
  patchEmbeddingType,
  positionalEncodingType,
  selfAttentionType,
  multiHeadAttentionType,
  transformerEncoderLayerType,
  tokensToFeatureMapType,
  graphInputType,
  graphOutputType,
]

export const defaultNodeCatalog = createNodeCatalog(DEFAULT_NODE_TYPES)
