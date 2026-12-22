import type { NodeTypeDef } from '../node-type'
import { CONTEXTS_2D_TRANSFORMER, inputPort, outputPort } from '../node-type'

/**
 * LayerNorm(Layer Normalization)。
 *
 * proto: LayerNormSpec
 * ポート: NodePorts.hpp の nodePortsOf(const LayerNormSpec&)
 *         入力 x / 出力 y。**どちらも種類は Any**
 *
 * トークン列では D の方向、特徴マップでは画素ごとに C の方向で正規化する。
 */
export const layerNormType = {
  editorOnly: false,
  typeId: 'layer_norm',
  label: 'LayerNorm',
  category: 'normalization',
  description:
    'トークンごと(特徴マップなら画素ごと)に正規化する。BatchNorm と違い、バッチの大きさに左右されない。',
  inputs: [inputPort('x', { kind: 'any' })],
  outputs: [outputPort('y', 'any')],
  params: {
    num_features: {
      kind: 'int',
      label: '特徴数',
      default: 64,
      min: 1,
      help: 'トークン列なら埋め込みの次元 D、特徴マップならチャンネル数 C。',
    },
    eps: {
      kind: 'float',
      label: 'eps',
      default: 1e-5,
      exclusiveMin: 0,
      help: '0 除算を防ぐために分母に足す小さな値。',
    },
  },
  contexts: CONTEXTS_2D_TRANSFORMER,
  summaryTemplate: '{num_features}',
} satisfies NodeTypeDef
