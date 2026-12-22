import type { NodeTypeDef } from '../node-type'
import { CONTEXTS_2D_TRANSFORMER, inputPort, outputPort } from '../node-type'

/**
 * TransformerEncoderLayer(Transformer の encoder 1 ブロック)。
 *
 * proto: TransformerEncoderLayerSpec
 * ポート: NodePorts.hpp の nodePortsOf(const TransformerEncoderLayerSpec&)
 *         入力 x(tokens)/ 出力 y(tokens)
 *
 * Self-Attention + 全結合 2 層(embed_dim → feedforward_dim → embed_dim)を、
 * 残差接続と LayerNorm でつないだもの。何段も重ねて使う。
 */
export const transformerEncoderLayerType = {
  editorOnly: false,
  typeId: 'transformer_encoder_layer',
  label: 'TransformerEncoderLayer',
  category: 'attention',
  description:
    'Self-Attention と全結合を、残差接続と LayerNorm でまとめた 1 ブロック。形は変わらない。',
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
    },
    feedforward_dim: {
      kind: 'int',
      label: '全結合の中間の次元',
      default: 256,
      min: 1,
      help: 'embed_dim の 4 倍がよく使われる。',
    },
    dropout: {
      kind: 'float',
      label: 'dropout',
      default: 0.1,
      min: 0,
      exclusiveMax: 1,
    },
    activation_type: {
      kind: 'enum',
      label: '活性化関数',
      default: 'ACTIVATION_TYPE_GELU',
      options: [
        { value: 'ACTIVATION_TYPE_RELU', label: 'ReLU' },
        { value: 'ACTIVATION_TYPE_GELU', label: 'GELU' },
      ],
      help: '全結合の間で使う。ViT は GELU、原論文は ReLU。',
    },
    norm_first: {
      kind: 'bool',
      label: 'pre-norm',
      default: true,
      help: 'オンなら LayerNorm を Attention・全結合の前に置く(ViT)。学習が安定しやすい。オフなら後ろに置く(原論文)。',
    },
  },
  contexts: CONTEXTS_2D_TRANSFORMER,
  summaryTemplate: 'D{embed_dim}, h{num_heads}, ff{feedforward_dim}',
} satisfies NodeTypeDef
