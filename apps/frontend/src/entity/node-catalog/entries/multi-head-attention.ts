import type { NodeTypeDef } from '../node-type'
import { CONTEXTS_2D_TRANSFORMER, inputPort, outputPort } from '../node-type'

/**
 * MultiHeadAttention(query と key / value を別につなぐ注意。Cross-Attention)。
 *
 * proto: MultiHeadAttentionSpec
 * ポート: NodePorts.hpp の nodePortsOf(const MultiHeadAttentionSpec&)
 *         入力 query / key / value(すべて tokens)/ 出力 y(tokens)
 *
 * 出力のトークン数は query と同じ。key と value のトークン数はそろえる。
 * 3 つに同じ出力をつなげば SelfAttention と同じになる。
 */
export const multiHeadAttentionType = {
  editorOnly: false,
  typeId: 'multi_head_attention',
  label: 'MultiHeadAttention',
  category: 'attention',
  description:
    'query の各トークンを、key との関係に応じた value の重み付き和で更新する。別の系列の情報を取り込むときに使う。',
  inputs: [
    inputPort('query', { kind: 'tokens' }),
    inputPort('key', { kind: 'tokens' }),
    inputPort('value', { kind: 'tokens' }),
  ],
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
