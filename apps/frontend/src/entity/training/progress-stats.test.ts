import { describe, expect, it } from 'vitest'

import type { LayerEpochStats, WeightSnapshot } from '../trained-model/layer-stats'

import type { TrainingProgress } from './progress'
import { appendGradNormPoint, appendLayerEpoch, appendSnapshots } from './progress-stats'

const layer = (nodeId: string, gradNormMean: number | null = 1): LayerEpochStats => ({
  nodeId,
  gradNormMean,
  gradNormMax: 2,
  weightNorm: 3,
  updateRatio: null,
  nonfiniteBatches: 0,
  distanceFromInit: null,
  cosineToInit: null,
  distanceFromPrevious: null,
})

const snapshot = (epoch: number, patch: Partial<WeightSnapshot> = {}): WeightSnapshot => ({
  epoch,
  isInit: epoch === 0,
  isFixed: true,
  isBest: false,
  precision: 'fp32',
  bytes: 100,
  ...patch,
})

const progress = (patch: Partial<TrainingProgress>): TrainingProgress => ({
  epoch: 1,
  trainLoss: 0.5,
  valLoss: 0.6,
  status: 'running',
  metrics: null,
  epochElapsedMs: 0,
  totalElapsedMs: 0,
  errorMessage: null,
  learningRate: null,
  modelStats: { layers: [layer('conv')], gradNormMean: 0.5, gradNormMax: 1.5 },
  snapshots: [],
  ...patch,
})

describe('appendGradNormPoint', () => {
  it('モデル全体の勾配ノルムを加え、同じエポックは置き換え、エポックの順に保つ', () => {
    const first = appendGradNormPoint([], progress({ epoch: 2 }))
    const second = appendGradNormPoint(first, progress({ epoch: 1 }))
    const replaced = appendGradNormPoint(
      second,
      progress({ epoch: 2, modelStats: { layers: [], gradNormMean: 0.1, gradNormMax: null } }),
    )
    expect(replaced).toEqual([
      { epoch: 1, mean: 0.5, max: 1.5 },
      { epoch: 2, mean: 0.1, max: null },
    ])
  })

  it('epoch 0 と、層ごとの状態を送らない古いサーバー(null)は加えない', () => {
    expect(appendGradNormPoint([], progress({ epoch: 0 }))).toEqual([])
    expect(appendGradNormPoint([], progress({ modelStats: null }))).toEqual([])
  })
})

describe('appendLayerEpoch', () => {
  it('ノードごとの値をエポックの列に加え、同じエポックは置き換える', () => {
    const first = appendLayerEpoch([], progress({ epoch: 1 }))
    const replaced = appendLayerEpoch(
      first,
      progress({
        epoch: 1,
        modelStats: { layers: [layer('conv', 9)], gradNormMean: 9, gradNormMax: 9 },
      }),
    )
    expect(replaced).toEqual([{ epoch: 1, values: [layer('conv', 9)] }])
  })

  it('epoch 0・null・ノードが 1 つもない進捗は加えない', () => {
    expect(appendLayerEpoch([], progress({ epoch: 0 }))).toEqual([])
    expect(appendLayerEpoch([], progress({ modelStats: null }))).toEqual([])
    expect(
      appendLayerEpoch(
        [],
        progress({ modelStats: { layers: [], gradNormMean: null, gradNormMax: null } }),
      ),
    ).toEqual([])
  })
})

describe('appendSnapshots', () => {
  it('届いたスナップショットを加える(初期の重みは最初のエポックと一緒に届く)', () => {
    const first = appendSnapshots([], progress({ epoch: 1, snapshots: [snapshot(1), snapshot(0)] }))
    const second = appendSnapshots(first, progress({ epoch: 2, snapshots: [snapshot(2)] }))
    expect(second.map((s) => s.epoch)).toEqual([0, 1, 2])
  })

  it('再接続で同じエポックが再び届いても重ならない', () => {
    const first = appendSnapshots([], progress({ epoch: 2, snapshots: [snapshot(2)] }))
    const again = appendSnapshots(
      first,
      progress({ epoch: 2, snapshots: [snapshot(2, { isBest: true })] }),
    )
    expect(again).toEqual([snapshot(2, { isBest: true })])
  })
})
