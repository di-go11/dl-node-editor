import type { NodeTypeDef } from '../node-type'
import { CONTEXTS_2D_TRANSFORMER, inputPort, outputPort } from '../node-type'

/**
 * SelfAttention(Multi-head Self-Attention)。
 *
 * proto: SelfAttentionSpec
 * ポート: NodePorts.hpp の nodePortsOf(const SelfAttentionSpec&)
 *         入力 x(tokens)/ 出力 y(tokens)
 *
 * query = key = value = x。残差接続(x + Attention(x))は Add で組む。
 */
export const selfAttentionType = {
  editorOnly: false,
  typeId: 'self_attention',
  label: 'SelfAttention',
  category: 'attention',
  description:
    'トークンどうしの関係から、各トークンを他のトークンの重み付き和で更新する。形は変わらない。',
  inputs: [inputPort('x', { kind: 'tokens' })],
  outputs: [outputPort('y', 'tokens')],
  params: {
    embed_dim: {
      kind: 'int',
      label: '埋め込みの次元',
      default: 64,
      min: 1,
      help: '入力のトークン列の D と同じにする。num_heads で割り切れる必要がある。',
    },
    num_heads: {
      kind: 'int',
      label: 'ヘッド数',
      default: 4,
      min: 1,
      help: 'embed_dim をこの数に等分して、別々に注意を計算する。',
    },
    dropout: {
      kind: 'float',
      label: 'dropout',
      default: 0,
      min: 0,
      exclusiveMax: 1,
      help: 'attention の重みにかける dropout の確率。',
    },
    bias: {
      kind: 'bool',
      label: 'バイアス',
      default: true,
      help: 'query / key / value と出力の射影にバイアスを持たせるか。',
    },
  },
  contexts: CONTEXTS_2D_TRANSFORMER,
  summaryTemplate: 'D{embed_dim}, h{num_heads}',
} satisfies NodeTypeDef
