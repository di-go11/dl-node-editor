import type { NodeTypeDef } from '../node-type'
import { CONTEXTS_2D_TRANSFORMER, inputPort, outputPort } from '../node-type'

/**
 * PatchEmbedding(特徴マップ → トークン列)。ViT の入口。
 *
 * proto: PatchEmbeddingSpec
 * ポート: NodePorts.hpp の nodePortsOf(const PatchEmbeddingSpec&)
 *         入力 x(feature)/ 出力 y(tokens)
 *
 * patch_size × patch_size の窓ごとに 1 トークンにする。トークン数は
 * L = (H / patch_size) × (W / patch_size) で、行優先(左上から右へ)に並ぶ。
 */
export const patchEmbeddingType = {
  editorOnly: false,
  typeId: 'patch_embedding',
  label: 'PatchEmbedding',
  category: 'attention',
  description:
    '特徴マップをパッチに分けてトークン列にする。H と W は patch_size で割り切れる必要がある。',
  inputs: [inputPort('x')],
  outputs: [outputPort('y', 'tokens')],
  params: {
    in_channels: {
      kind: 'int',
      label: '入力チャンネル数',
      default: 64,
      min: 1,
    },
    embed_dim: {
      kind: 'int',
      label: '埋め込みの次元',
      default: 64,
      min: 1,
      help: 'トークン 1 つの次元 D。後ろの Attention 系の層の embed_dim と同じにする。',
    },
    patch_size: {
      kind: 'int',
      label: 'パッチの大きさ',
      default: 1,
      min: 1,
      help: '1 なら画素ごとに 1 トークン(CNN の特徴マップをそのままトークン列にする)。画像から直接作るなら 16 など。',
    },
  },
  contexts: CONTEXTS_2D_TRANSFORMER,
  summaryTemplate: '{in_channels}→{embed_dim}, p{patch_size}',
} satisfies NodeTypeDef
