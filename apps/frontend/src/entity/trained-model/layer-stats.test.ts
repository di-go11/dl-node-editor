import { describe, expect, it } from 'vitest'

import { nodeId } from '../model-graph/node-id'
import type { ModelGraph } from '../model-graph/model-graph'
import { GRAPH_INPUT, nodeOutput } from '../model-graph/port'

import type {
  ChannelVector,
  EpochValues,
  GraphNodeOutline,
  LayerEpochStats,
  ParameterEpochStats,
} from './layer-stats'
import {
  batchNormAfter,
  channelVectorsToCsv,
  colorPositionOf,
  formatBytes,
  layerHeatmap,
  layerNodeIds,
  layerStatsToCsv,
  nodeLabel,
  nonfiniteWarnings,
  outlineOfGraph,
  parameterNames,
  parameterStatsToCsv,
  seriesOf,
  snapshotListOf,
  snapshotReasons,
  snapshotsToCsv,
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

describe('CSV(パラメータ・チャネル・スナップショット)', () => {
  const outline: readonly GraphNodeOutline[] = [{ id: 'conv', type: 'conv2d', inputIds: [] }]
  const parameter = (patch: Partial<ParameterEpochStats> = {}): ParameterEpochStats => ({
    nodeId: 'conv',
    name: 'weight',
    isBuffer: false,
    shape: [4, 3, 1, 1],
    numel: 12,
    l2Norm: 1.5,
    mean: 0,
    std: null,
    min: -1,
    max: 1,
    nearZeroRatio: 0.25,
    histogram: [3, 9],
    ...patch,
  })

  it('パラメータの要約は 1 行 = 1 エポック × 1 パラメータ。形は 4x3x1x1、ヒストグラムは区間ごとの列', () => {
    const csv = parameterStatsToCsv(
      [
        { epoch: 1, values: [parameter()] },
        { epoch: 2, values: [parameter({ name: 'bias', shape: [4], numel: 4, histogram: [4] })] },
      ],
      outline,
    )
    expect(csv.split('\r\n')).toEqual([
      'epoch,node_id,node_type,name,is_buffer,shape,numel,l2_norm,mean,std,min,max,near_zero_ratio,hist_0,hist_1',
      '1,conv,conv2d,weight,false,4x3x1x1,12,1.5,0,,-1,1,0.25,3,9',
      '2,conv,conv2d,bias,false,4,4,1.5,0,,-1,1,0.25,4,',
      '',
    ])
  })

  it('チャネルのベクトルは 1 行 = 1 チャネルの縦長の形。null は空', () => {
    const vector: ChannelVector = {
      nodeId: 'conv',
      name: 'weight',
      isBuffer: false,
      reduction: 'out_norm',
      values: [0.5, null],
    }
    expect(channelVectorsToCsv([{ epoch: 3, values: [vector] }], null).split('\r\n')).toEqual([
      'epoch,node_id,node_type,name,is_buffer,reduction,channel,value',
      '3,conv,,weight,false,out_norm,0,0.5',
      '3,conv,,weight,false,out_norm,1,',
      '',
    ])
  })

  it('スナップショットの一覧と合計の大きさ', () => {
    const snapshots = [
      { epoch: 0, isInit: true, isFixed: true, isBest: false, precision: 'fp32', bytes: 10 },
      { epoch: 5, isInit: false, isFixed: false, isBest: true, precision: 'fp16', bytes: 5 },
    ] as const
    expect(snapshotListOf(snapshots).totalBytes).toBe(15)
    expect(snapshotsToCsv(snapshots).split('\r\n')).toEqual([
      'epoch,is_init,is_fixed,is_best,precision,bytes',
      '0,true,true,false,fp32,10',
      '5,false,false,true,fp16,5',
      '',
    ])
  })
})

describe('outlineOfGraph', () => {
  it('エディタのグラフから、ノードの種類と入力元(グラフ入力は除く)を作る', () => {
    const graph: ModelGraph = {
      nodes: [
        {
          id: nodeId('conv'),
          spec: { kind: 'conv2d', params: {} },
          inputs: [{ port: 'x', source: GRAPH_INPUT }],
        },
        {
          id: nodeId('bn'),
          spec: { kind: 'batch_norm', params: {} },
          inputs: [{ port: 'x', source: nodeOutput(nodeId('conv'), 'y') }],
        },
      ],
      outputs: [],
    }
    const outline = outlineOfGraph(graph)
    expect(outline).toEqual([
      { id: 'conv', type: 'conv2d', inputIds: [] },
      { id: 'bn', type: 'batch_norm', inputIds: ['conv'] },
    ])
    expect(batchNormAfter('conv', outline)).toBe('bn')
  })
})
