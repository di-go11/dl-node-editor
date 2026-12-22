import { describe, expect, it } from 'vitest'

import type { EpochValues, GraphNodeOutline, LayerEpochStats } from './layer-stats'
import {
  batchNormAfter,
  colorPositionOf,
  formatBytes,
  layerHeatmap,
  layerNodeIds,
  layerStatsToCsv,
  nodeLabel,
  nonfiniteWarnings,
  parameterNames,
  seriesOf,
  snapshotReasons,
} from './layer-stats'

const layer = (nodeId: string, patch: Partial<LayerEpochStats> = {}): LayerEpochStats => ({
  nodeId,
  gradNormMean: 1,
  gradNormMax: 2,
  weightNorm: 3,
  updateRatio: 1e-3,
  nonfiniteBatches: 0,
  distanceFromInit: 0.1,
  cosineToInit: 0.99,
  distanceFromPrevious: null,
  ...patch,
})

const epochs: readonly EpochValues<LayerEpochStats>[] = [
  { epoch: 1, values: [layer('conv_1', { gradNormMean: 1e-4 }), layer('bn_1')] },
  {
    epoch: 2,
    values: [
      layer('conv_1', { gradNormMean: null, nonfiniteBatches: 3 }),
      layer('bn_1'),
      layer('fc'),
    ],
  },
]

const outline: readonly GraphNodeOutline[] = [
  { id: 'conv_1', type: 'conv2d', inputIds: [] },
  { id: 'bn_1', type: 'batch_norm', inputIds: ['conv_1'] },
  { id: 'conv_2', type: 'conv2d', inputIds: ['bn_1'] },
  { id: 'add', type: 'add', inputIds: ['conv_2', 'bn_1'] },
  { id: 'fc', type: 'linear', inputIds: ['add'] },
]

describe('layerHeatmap', () => {
  it('ノードは最初に現れた順(実行順)、そのエポックに行のないマスと値のないマスは null', () => {
    const heatmap = layerHeatmap(epochs, 'gradNormMean')
    expect(heatmap.nodeIds).toEqual(['conv_1', 'bn_1', 'fc'])
    expect(heatmap.epochs).toEqual([1, 2])
    expect(heatmap.rows).toEqual([
      [1e-4, null],
      [1, 1],
      [null, 1],
    ])
    expect(layerNodeIds(epochs)).toEqual(heatmap.nodeIds)
  })
})

describe('colorPositionOf', () => {
  it('log では log10 で 0〜1 に並べ、0 以下は最小、null は null', () => {
    const position = colorPositionOf([1e-6, 1e-4, 1e-2, null], 'log')
    expect(position(1e-6)).toBe(0)
    expect(position(1e-4)).toBeCloseTo(0.5)
    expect(position(1e-2)).toBe(1)
    expect(position(0)).toBe(0)
    expect(position(null)).toBeNull()
  })

  it('linear ではそのまま並べる。値が 1 つなら真ん中、値がなければすべて null', () => {
    expect(colorPositionOf([0, 2], 'linear')(1)).toBeCloseTo(0.5)
    expect(colorPositionOf([3, 3], 'linear')(3)).toBe(0.5)
    expect(colorPositionOf([null], 'log')(1)).toBeNull()
  })
})

describe('nonfiniteWarnings', () => {
  it('NaN / Inf のバッチがあったノードとエポックだけを返す', () => {
    expect(nonfiniteWarnings(epochs)).toEqual([{ nodeId: 'conv_1', epoch: 2, batches: 3 }])
  })
})

describe('ノードの表示名と Conv → BN の組', () => {
  it('グラフがあれば種類を付け、なければ ID だけ', () => {
    expect(nodeLabel('conv_1', outline)).toBe('conv2d conv_1')
    expect(nodeLabel('conv_1', null)).toBe('conv_1')
    expect(nodeLabel('missing', outline)).toBe('missing')
  })

  it('Conv の出力だけを受ける BN を返す。Conv でない・直後が BN でないなら null', () => {
    expect(batchNormAfter('conv_1', outline)).toBe('bn_1')
    expect(batchNormAfter('conv_2', outline)).toBeNull()
    expect(batchNormAfter('bn_1', outline)).toBeNull()
    expect(batchNormAfter('conv_1', null)).toBeNull()
  })
})

describe('layerStatsToCsv', () => {
  it('1 行 = 1 エポック × 1 ノード。null は空、種類はグラフから', () => {
    const csv = layerStatsToCsv([{ epoch: 1, values: [layer('conv_1')] }], outline)
    expect(csv.split('\r\n')).toEqual([
      'epoch,node_id,node_type,grad_norm_mean,grad_norm_max,weight_norm,update_ratio,nonfinite_batches,distance_from_init,cosine_to_init,distance_from_previous',
      '1,conv_1,conv2d,1,2,3,0.001,0,0.1,0.99,',
      '',
    ])
  })
})

describe('パラメータの系列', () => {
  it('名前は最初に現れた順、系列はそのエポックに行があるものだけ', () => {
    const params = [
      { epoch: 1, values: [{ name: 'weight', v: 1 }] },
      {
        epoch: 2,
        values: [
          { name: 'weight', v: 2 },
          { name: 'bias', v: 3 },
        ],
      },
    ]
    expect(parameterNames(params)).toEqual(['weight', 'bias'])
    expect(seriesOf(params, 'bias')).toEqual([{ epoch: 2, value: { name: 'bias', v: 3 } }])
  })
})

describe('スナップショットの表示', () => {
  it('理由を並べる(初期の重みは「固定のエポック」と重ねない)', () => {
    const base = { epoch: 0, precision: 'fp32' as const, bytes: 1 }
    expect(snapshotReasons({ ...base, isInit: true, isFixed: true, isBest: false })).toBe(
      '初期の重み',
    )
    expect(snapshotReasons({ ...base, isInit: false, isFixed: true, isBest: true })).toBe(
      '固定のエポック / best',
    )
  })

  it('大きさは 1024 単位で出す', () => {
    expect(formatBytes(512)).toBe('512 B')
    expect(formatBytes(1536)).toBe('1.5 KiB')
    expect(formatBytes(120 * 1024 * 1024)).toBe('120.0 MiB')
  })
})
