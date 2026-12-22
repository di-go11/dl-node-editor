import type { NodeTypeDef } from '../node-type'
import { CONTEXTS_2D_TRANSFORMER, inputPort, outputPort } from '../node-type'

/**
 * TokensToFeatureMap(トークン列 → 特徴マップ)。Transformer の後に Conv 系へ戻すときに使う。
 *
 * proto: TokensToFeatureMapSpec
 * ポート: NodePorts.hpp の nodePortsOf(const TokensToFeatureMapSpec&)
 *         入力 x(tokens)/ 出力 y(feature)
 *
 * トークン列の形からは縦横が決まらないので、height と width を指定する。
 * PatchEmbedding の出力を戻すなら、height = 入力の H / patch_size、width = W / patch_size。
 */
export const tokensToFeatureMapType = {
  editorOnly: false,
  typeId: 'tokens_to_feature_map',
  label: 'TokensToFeatureMap',
  category: 'attention',
  description:
    'トークン列を特徴マップ(チャンネル数 = 埋め込みの次元)に並べ直す。height × width はトークン数と同じにする。',
  inputs: [inputPort('x', { kind: 'tokens' })],
  outputs: [outputPort('y')],
  params: {
    height: {
      kind: 'int',
      label: '高さ',
      default: 16,
      min: 1,
      help: 'PatchEmbedding の出力を戻すなら、その入力の H / patch_size。',
    },
    width: {
      kind: 'int',
      label: '幅',
      default: 16,
      min: 1,
      help: 'PatchEmbedding の出力を戻すなら、その入力の W / patch_size。',
    },
  },
  contexts: CONTEXTS_2D_TRANSFORMER,
  summaryTemplate: '{height}×{width}',
} satisfies NodeTypeDef
