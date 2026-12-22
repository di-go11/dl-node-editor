import { describe, expect, it } from 'vitest'

import type { LossLandscape, WeightTrajectory } from './weight-analysis'
import {
  DEFAULT_LANDSCAPE_OPTIONS,
  formatRatio,
  landscapeArrows,
  landscapeOptionsError,
  landscapeSummary,
  landscapeCenter,
  landscapeToCsv,
  tangentPlane,
  trajectoryToCsv,
} from './weight-analysis'

/** loss = x² + 4y² + 1 の 3×3 の地形(−∇L = (−2x, −8y)) */
function bowl(): LossLandscape {
  const xs = [-1, 0, 1]
  const ys = [-0.5, 0, 0.5]
  return {
    nodeId: 'conv1',
    centerEpoch: 4,
    parameterCount: 10,
    directionKind: 'pca',
    xs,
    ys,
    losses: ys.map((y) => xs.map((x) => x * x + 4 * y * y + 1)),
    gradX: ys.map(() => xs.map((x) => -2 * x)),
    gradY: ys.map((y) => xs.map(() => -8 * y)),
    trajectory: [],
    explainedVarianceRatio: [0.8, 0.15],
  }
}

describe('landscapeOptionsError', () => {
  it('既定値は正しい', () => {
    expect(landscapeOptionsError(DEFAULT_LANDSCAPE_OPTIONS)).toBeNull()
  })

  it('偶数・範囲の外の格子、バッチの数、倍率を断る', () => {
    expect(landscapeOptionsError({ ...DEFAULT_LANDSCAPE_OPTIONS, gridSize: 14 })).not.toBeNull()
    expect(landscapeOptionsError({ ...DEFAULT_LANDSCAPE_OPTIONS, gridSize: 43 })).not.toBeNull()
    expect(landscapeOptionsError({ ...DEFAULT_LANDSCAPE_OPTIONS, batchCount: 0 })).not.toBeNull()
    expect(landscapeOptionsError({ ...DEFAULT_LANDSCAPE_OPTIONS, rangeScale: 0 })).not.toBeNull()
    expect(
      landscapeOptionsError({ ...DEFAULT_LANDSCAPE_OPTIONS, rangeScale: Number.NaN }),
    ).not.toBeNull()
  })
})

describe('landscapeSummary', () => {
  it('中心・最小・最大と、端の上がり方', () => {
    const summary = landscapeSummary(bowl())
    expect(summary).not.toBeNull()
    expect(summary?.centerLoss).toBe(1)
    expect(summary?.minLoss).toBe(1)
    expect(summary?.minAt).toEqual({ x: 0, y: 0 })
    expect(summary?.maxLoss).toBe(3)
    expect(summary?.centerSlope).toBe(0)
    // 端の 8 点: 2,2,2,2(角を除く辺の中点は 2)と角の 3,3,3,3 → 中央値は 3(並べて 4 番目)
    expect(summary?.edgeRise).toBe(3)
  })

  it('格子が空なら null', () => {
    expect(landscapeSummary({ ...bowl(), xs: [], losses: [] })).toBeNull()
  })
})

describe('landscapeArrows', () => {
  it('下り坂の向きを指し、いちばん長い矢印は格子の間隔の 0.9 倍', () => {
    const arrows = landscapeArrows(bowl())
    expect(arrows).toHaveLength(9)
    const right = arrows.find((a) => a.x === 1 && a.y === 0)
    expect(right?.dx).toBeLessThan(0) // x = 1 では −x の向きが下り
    expect(right?.dy).toBeCloseTo(0)
    const longest = Math.max(...arrows.map((a) => Math.hypot(a.dx / 1, a.dy / 0.5)))
    expect(longest).toBeCloseTo(0.9)
    const center = arrows.find((a) => a.x === 0 && a.y === 0)
    expect(center?.magnitude).toBe(0)
  })

  it('大きな格子は一辺 maxPerSide 本まで間引く', () => {
    const n = 41
    const xs = Array.from({ length: n }, (_, i) => i - 20)
    const landscape: LossLandscape = {
      ...bowl(),
      xs,
      ys: xs,
      losses: xs.map(() => xs.map(() => 1)),
      gradX: xs.map(() => xs.map(() => 1)),
      gradY: xs.map(() => xs.map(() => 0)),
    }
    const arrows = landscapeArrows(landscape, 15)
    // stride = ceil(41 / 15) = 3 → 一辺 14 本
    expect(arrows).toHaveLength(14 * 14)
  })

  it('勾配がすべて 0 なら矢印なし', () => {
    const flat = {
      ...bowl(),
      gradX: [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
      ],
      gradY: [
        [0, 0, 0],
        [0, 0, 0],
        [0, 0, 0],
      ],
    }
    expect(landscapeArrows(flat)).toEqual([])
  })
})

describe('tangentPlane', () => {
  /** loss = 2 + x − 3y の平らな地形(−∇L = (−1, 3))。接平面は地形そのものと一致する */
  function slope(): LossLandscape {
    const xs = [-1, 0, 1]
    const ys = [-1, 0, 1]
    return {
      ...bowl(),
      xs,
      ys,
      losses: ys.map((y) => xs.map((x) => 2 + x - 3 * y)),
      gradX: ys.map(() => xs.map(() => -1)),
      gradY: ys.map(() => xs.map(() => 3)),
    }
  }

  it('中心は格子の真ん中の点', () => {
    expect(landscapeCenter(bowl())).toEqual({ ix: 1, iy: 1, x: 0, y: 0 })
  })

  it('一次の地形なら、接平面は地形と一致する', () => {
    const plane = tangentPlane(slope(), false)
    expect(plane).toEqual(slope().losses)
  })

  it('谷底(勾配 0)なら水平', () => {
    const plane = tangentPlane(bowl(), false)
    expect(plane?.flat().every((v) => v === 1)).toBe(true)
  })

  it('対数なら log10 L の接平面(傾きを L ln 10 で割る)', () => {
    const plane = tangentPlane(slope(), true)
    // 中心は log10(2)、x 方向の傾きは ∂L/∂x / (2 ln 10) = 1 / (2 ln 10)
    expect(plane?.[1]?.[1]).toBeCloseTo(Math.log10(2))
    expect((plane?.[1]?.[2] ?? 0) - (plane?.[1]?.[1] ?? 0)).toBeCloseTo(1 / (2 * Math.LN10))
  })

  it('対数で中心の loss が 0 以下なら描けない', () => {
    const zero = {
      ...slope(),
      losses: [
        [1, 1, 1],
        [1, 0, 1],
        [1, 1, 1],
      ],
    }
    expect(tangentPlane(zero, true)).toBeNull()
    expect(tangentPlane(zero, false)).not.toBeNull()
  })
})

describe('CSV', () => {
  it('地形は 1 行 = 格子の点', () => {
    const csv = landscapeToCsv(bowl())
    const lines = csv.trim().split('\n')
    expect(lines[0]).toBe('node_id,center_epoch,direction_kind,x,y,loss,neg_grad_x,neg_grad_y')
    expect(lines).toHaveLength(1 + 9)
    expect(lines[1]).toBe('conv1,4,pca,-1,-0.5,3,2,4')
  })

  it('軌跡は 1 行 = エポック。モデル全体は (model)', () => {
    const trajectory: WeightTrajectory = {
      nodeId: null,
      centerEpoch: 2,
      parameterCount: 3,
      points: [
        { epoch: 0, x: -1, y: 0.5, z: 0 },
        { epoch: 2, x: 0, y: 0, z: 0 },
      ],
      explainedVarianceRatio: [1],
    }
    expect(trajectoryToCsv(trajectory)).toBe(
      'node_id,center_epoch,epoch,pc1,pc2,pc3\n(model),2,0,-1,0.5,0\n(model),2,2,0,0,0\n',
    )
  })
})

describe('formatRatio', () => {
  it('百分率で小数 1 桁', () => {
    expect(formatRatio(0.88377)).toBe('88.4%')
    expect(formatRatio(undefined)).toBe('—')
  })
})
