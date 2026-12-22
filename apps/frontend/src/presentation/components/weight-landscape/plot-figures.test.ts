import { describe, expect, it } from 'vitest'

import type { LossLandscape, WeightTrajectory } from '../../../entity/trained-model/weight-analysis'

import type { ChartTheme } from './plot-figures'
import {
  landscapeContourFigure,
  landscapeSurfaceFigure,
  pcAxisTitle,
  trajectoryFigure,
} from './plot-figures'

const theme: ChartTheme = {
  text: '#111',
  muted: '#666',
  border: '#ddd',
  surface: '#fff',
  series1: '#00f',
  series2: '#f80',
  arrow: '#111',
}

const trajectory: WeightTrajectory = {
  nodeId: null,
  centerEpoch: 8,
  parameterCount: 10,
  points: [
    { epoch: 0, x: -2, y: 1, z: 0 },
    { epoch: 4, x: -1, y: 0, z: 0.5 },
    { epoch: 8, x: 0, y: 0, z: 0 },
  ],
  explainedVarianceRatio: [0.9, 0.08, 0.02],
}

const landscape: LossLandscape = {
  nodeId: 'conv_1',
  centerEpoch: 8,
  parameterCount: 10,
  directionKind: 'pca',
  xs: [-1, 0, 1],
  ys: [-1, 0, 1],
  losses: [
    [10, 1, 10],
    [1, 0.1, 1],
    [10, 1, 10],
  ],
  gradX: [
    [1, 0, -1],
    [1, 0, -1],
    [1, 0, -1],
  ],
  gradY: [
    [1, 1, 1],
    [0, 0, 0],
    [-1, -1, -1],
  ],
  trajectory: [
    { epoch: 0, x: -1, y: 0.5, z: 0 },
    { epoch: 8, x: 0, y: 0, z: 0 },
  ],
  explainedVarianceRatio: [0.9, 0.08],
}

describe('trajectoryFigure', () => {
  it('点の線、移動の向きのコーン、中心の印', () => {
    const { data, layout } = trajectoryFigure(trajectory, theme)
    expect(data.map((d) => d.type)).toEqual(['scatter3d', 'cone', 'scatter3d'])
    const cone = data[1] as { u: number[]; x: number[] }
    // 0 → 4 の区間の中点と向き
    expect(cone.x[0]).toBe(-1.5)
    expect(cone.u[0]).toBe(1)
    expect(layout.scene?.xaxis?.title).toEqual({ text: 'PC1 (90.0%)' })
  })

  it('点が 1 つならコーンを出さない', () => {
    const single = { ...trajectory, points: [{ epoch: 8, x: 0, y: 0, z: 0 }] }
    expect(trajectoryFigure(single, theme).data.map((d) => d.type)).toEqual([
      'scatter3d',
      'scatter3d',
    ])
  })
})

describe('landscapeContourFigure', () => {
  it('対数の loss の等高線、矢印、軌跡', () => {
    const { data, layout } = landscapeContourFigure(landscape, theme, true)
    const contour = data[0] as { z: (number | null)[][] }
    expect(contour.z[1]?.[1]).toBeCloseTo(-1)
    expect(contour.z[0]?.[0]).toBeCloseTo(1)
    // 格子の 9 点すべてに矢印を置く(中心は勾配が 0 なので長さ 0)
    expect(layout.annotations).toHaveLength(9)
    expect(data.at(-1)?.name).toBe('学習の軌跡(面に射影)')
  })

  it('対数でなければ loss をそのまま使う。0 以下の loss は対数では表示しない', () => {
    const zero = {
      ...landscape,
      losses: [
        [0, 1, 1],
        [1, 1, 1],
        [1, 1, 1],
      ],
    }
    const linear = landscapeContourFigure(zero, theme, false).data[0] as { z: (number | null)[][] }
    expect(linear.z[0]?.[0]).toBe(0)
    const log = landscapeContourFigure(zero, theme, true).data[0] as { z: (number | null)[][] }
    expect(log.z[0]?.[0]).toBeNull()
  })

  it('乱数の方向なら軸の名前を変える', () => {
    const random = { ...landscape, directionKind: 'random' as const, trajectory: [] }
    const { layout } = landscapeContourFigure(random, theme, true)
    expect(layout.xaxis?.title).toEqual({ text: '乱数の方向 1' })
  })
})

describe('landscapeSurfaceFigure', () => {
  it('曲面と、下り坂の向きのコーン(高さは下がる)', () => {
    const { data } = landscapeSurfaceFigure(landscape, theme, false)
    expect(data.map((d) => d.type)).toEqual(['surface', 'cone'])
    const cone = data[1] as { w: number[]; u: number[] }
    // 勾配のある点ではコーンは下を向く
    cone.u.forEach((u, i) => {
      if (u !== 0) expect(cone.w[i]).toBeLessThan(0)
    })
  })
})

describe('pcAxisTitle', () => {
  it('寄与率がなければ —', () => {
    expect(pcAxisTitle(2, [0.9])).toBe('PC3 (—)')
  })
})
