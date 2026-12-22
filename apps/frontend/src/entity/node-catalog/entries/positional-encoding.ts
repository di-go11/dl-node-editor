import type { NodeTypeDef } from '../node-type'
import { CONTEXTS_2D_TRANSFORMER, inputPort, outputPort } from '../node-type'

/**
 * PositionalEncoding(位置の情報を足す)。
 *
 * proto: PositionalEncodingSpec / PositionalEncodingType
 * ポート: NodePorts.hpp の nodePortsOf(const PositionalEncodingSpec&)
 *         入力 x(tokens)/ 出力 y(tokens)
 *
 * Attention はトークンの並び順を区別しないので、位置を知らせるために使う。
 */
export const positionalEncodingType = {
  editorOnly: false,
  typeId: 'positional_encoding',
  label: 'PositionalEncoding',
  category: 'attention',
  description: 'トークンに位置の情報を足す。形は変わらない。',
  inputs: [inputPort('x', { kind: 'tokens' })],
  outputs: [outputPort('y', 'tokens')],
  params: {
    encoding_type: {
      kind: 'enum',
      label: '種類',
      default: 'POSITIONAL_ENCODING_TYPE_LEARNED',
      options: [
        { value: 'POSITIONAL_ENCODING_TYPE_LEARNED', label: 'Learned' },
        { value: 'POSITIONAL_ENCODING_TYPE_SINUSOIDAL', label: 'Sinusoidal' },
      ],
      help: 'Learned は位置ごとのベクトルを学習する(ViT)。Sinusoidal は sin / cos の固定値で、学習するパラメータを持たない。',
    },
    num_tokens: {
      kind: 'int',
      label: 'トークン数',
      default: 256,
      min: 1,
      help: 'Learned のとき、入力のトークン数 L と同じにする。Sinusoidal では使わない。',
    },
    embed_dim: {
      kind: 'int',
      label: '埋め込みの次元',
      default: 64,
      min: 1,
    },
  },
  contexts: CONTEXTS_2D_TRANSFORMER,
  summaryTemplate: '{encoding_type}',
} satisfies NodeTypeDef
