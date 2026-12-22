import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router'
import { describe, expect, it, vi } from 'vitest'

import { apiOk } from '../../application/ports/api-result'
import type { WeightAnalysisApi } from '../../application/ports/weight-analysis-api'
import type { TrainingHistory } from '../../entity/trained-model/history'
import type {
  AnalysisTarget,
  LossLandscape,
  WeightTrajectory,
} from '../../entity/trained-model/weight-analysis'
import type { TrainingStatus } from '../../entity/training/progress'
import { DependenciesContext } from '../app/dependencies'
import { fakeDependencies } from '../test-utils/fake-dependencies'

import { WeightLandscapePage } from './WeightLandscapePage'

// plotly は jsdom では描けないので、グラフの部品は説明だけを出す偽物にする
vi.mock('../components/weight-landscape/PlotlyChart', () => ({
  PlotlyChart: ({ label }: { readonly label: string }) => <div role="img" aria-label={label} />,
}))

const trajectory = (target: AnalysisTarget): WeightTrajectory => ({
  nodeId: target.nodeId,
  centerEpoch: target.centerEpoch ?? 8,
  parameterCount: target.nodeId === null ? 1000 : 10,
  points: [
    { epoch: 0, x: -2, y: 1, z: 0 },
    { epoch: 4, x: -1, y: 0.5, z: 0.1 },
    { epoch: 8, x: 0, y: 0, z: 0 },
  ],
  explainedVarianceRatio: [0.9, 0.08, 0.02],
})

const landscape: LossLandscape = {
  nodeId: null,
  centerEpoch: 8,
  parameterCount: 1000,
  directionKind: 'pca',
  xs: [-1, 0, 1],
  ys: [-1, 0, 1],
  losses: [
    [3, 2, 3],
    [2, 1, 2],
    [3, 2, 3],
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
  trajectory: [],
  explainedVarianceRatio: [0.9, 0.08],
}

function renderPage(
  options: {
    readonly runStatus?: TrainingStatus
    readonly snapshotEpochs?: readonly number[]
    readonly weightAnalysisApi?: Partial<WeightAnalysisApi>
  } = {},
) {
  const history: TrainingHistory = {
    modelId: 'model-1',
    modelName: 'segnet',
    runs: [
      {
        jobId: 'job-1',
        status: options.runStatus ?? 'completed',
        failureReason: null,
        startedAt: 't1',
        finishedAt: 't2',
        floatPrecision: 'fp32',
      },
    ],
    epochs: [],
  }
  const defaults = fakeDependencies()
  const getTrajectory = vi.fn((_modelId: string, target: AnalysisTarget) =>
    Promise.resolve(apiOk(trajectory(target))),
  )
  const computeLossLandscape = vi.fn(() => Promise.resolve(apiOk(landscape)))
  const snapshots = (options.snapshotEpochs ?? [0, 4, 8]).map((epoch) => ({
    epoch,
    isInit: epoch === 0,
    isFixed: epoch !== 0,
    isBest: false,
    precision: 'fp32' as const,
    bytes: 1,
  }))
  render(
    <DependenciesContext
      value={{
        ...defaults,
        trainedModelApi: {
          ...defaults.trainedModelApi,
          getHistory: () => Promise.resolve(apiOk(history)),
        },
        modelStatsApi: {
          ...defaults.modelStatsApi,
          getSnapshots: () => Promise.resolve(apiOk({ snapshots, totalBytes: 3 })),
          getLayerStats: () =>
            Promise.resolve(
              apiOk([
                {
                  epoch: 1,
                  values: ['conv_1', 'bn_1'].map((nodeId) => ({
                    nodeId,
                    gradNormMean: 1,
                    gradNormMax: 1,
                    weightNorm: 1,
                    updateRatio: 1,
                    nonfiniteBatches: 0,
                    distanceFromInit: null,
                    cosineToInit: null,
                    distanceFromPrevious: null,
                  })),
                },
              ]),
            ),
          getGraphOutline: () =>
            Promise.resolve(
              apiOk([
                { id: 'conv_1', type: 'conv2d', inputIds: [] },
                { id: 'bn_1', type: 'batch_norm', inputIds: ['conv_1'] },
              ]),
            ),
        },
        weightAnalysisApi: { getTrajectory, computeLossLandscape, ...options.weightAnalysisApi },
      }}
    >
      <MemoryRouter initialEntries={['/models/model-1/landscape']}>
        <Routes>
          <Route path="/models/:modelId/landscape" element={<WeightLandscapePage />} />
        </Routes>
      </MemoryRouter>
    </DependenciesContext>,
  )
  return { getTrajectory, computeLossLandscape }
}

describe('最適化軌跡', () => {
  it('開くとモデル全体の軌跡を求め、寄与率を出す', async () => {
    const { getTrajectory } = renderPage()
    const summary = await screen.findByRole('list', { name: '最適化軌跡の要約' })
    expect(within(summary).getByText('90.0%')).toBeInTheDocument()
    expect(within(summary).getByText('1,000')).toBeInTheDocument()
    expect(screen.getByRole('img', { name: /最適化軌跡/ })).toBeInTheDocument()
    expect(getTrajectory).toHaveBeenCalledWith('model-1', { nodeId: null, centerEpoch: null })
  })

  it('ノードと中心を選ぶと、そのノードだけで求め直す', async () => {
    const user = userEvent.setup()
    const { getTrajectory } = renderPage()
    await screen.findByRole('list', { name: '最適化軌跡の要約' })
    await user.selectOptions(screen.getByRole('combobox', { name: '対象' }), 'conv_1')
    await user.selectOptions(screen.getByRole('combobox', { name: '中心のスナップショット' }), '4')
    expect(getTrajectory).toHaveBeenLastCalledWith('model-1', { nodeId: 'conv_1', centerEpoch: 4 })
    // ノードの表示名には種類が付く
    expect(screen.getByRole('option', { name: 'batch_norm bn_1' })).toBeInTheDocument()
  })
})

describe('損失ランドスケープ', () => {
  it('押したときだけ計算し、要約を出す', async () => {
    const user = userEvent.setup()
    const { computeLossLandscape } = renderPage()
    await screen.findByRole('list', { name: '最適化軌跡の要約' })
    expect(computeLossLandscape).not.toHaveBeenCalled()
    await user.click(screen.getByRole('button', { name: '損失ランドスケープを計算する' }))
    const summary = await screen.findByRole('list', { name: '損失ランドスケープの要約' })
    // 端の 8 点(2,2,2,2,3,3,3,3)の中央値 3 ÷ 中心 1
    expect(within(summary).getByText('3.00 倍')).toBeInTheDocument()
    expect(computeLossLandscape).toHaveBeenCalledWith(
      'model-1',
      { nodeId: null, centerEpoch: null },
      { gridSize: 15, batchCount: 4, rangeScale: 1.25 },
    )
    await user.click(screen.getByRole('button', { name: '3 次元の曲面' }))
    expect(screen.getByRole('img', { name: /3 次元の曲面/ })).toBeInTheDocument()
    // 3 次元の曲面では、中心の接平面を重ねる(切り替えられる)
    const tangent = screen.getByRole('checkbox', { name: '中心の接平面を重ねる' })
    expect(tangent).toBeChecked()
    expect(screen.getByText(/中心での loss の一次近似/)).toBeInTheDocument()
    await user.click(tangent)
    expect(screen.queryByText(/中心での loss の一次近似/)).not.toBeInTheDocument()
  })

  it('偶数の格子は送らずに理由を出す', async () => {
    const user = userEvent.setup()
    renderPage()
    await screen.findByRole('list', { name: '最適化軌跡の要約' })
    const grid = screen.getByRole('spinbutton', { name: '格子の点の数(一辺)' })
    await user.clear(grid)
    await user.type(grid, '14')
    expect(screen.getByText('格子の点の数は 3〜41 の奇数にしてください。')).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '損失ランドスケープを計算する' })).toBeDisabled()
  })

  it('サーバーが断った理由を出す', async () => {
    const user = userEvent.setup()
    renderPage({
      weightAnalysisApi: {
        computeLossLandscape: () =>
          Promise.resolve({
            ok: false,
            error: {
              kind: 'http',
              status: 409,
              message: '学習サーバーが使用中です: 別の解析を実行中です',
            },
          }),
      },
    })
    await screen.findByRole('list', { name: '最適化軌跡の要約' })
    await user.click(screen.getByRole('button', { name: '損失ランドスケープを計算する' }))
    expect(await screen.findByText(/別の解析を実行中です/)).toBeInTheDocument()
  })
})

describe('解析できないとき', () => {
  it('学習中のモデルは解析しない', async () => {
    const { getTrajectory } = renderPage({ runStatus: 'running' })
    expect(await screen.findByText(/このモデルは学習中です/)).toBeInTheDocument()
    expect(screen.getByRole('button', { name: '損失ランドスケープを計算する' })).toBeDisabled()
    expect(getTrajectory).not.toHaveBeenCalled()
  })

  it('スナップショットがなければ、保存の仕方を案内する', async () => {
    renderPage({ snapshotEpochs: [] })
    expect(await screen.findByText(/重みのスナップショットがありません/)).toBeInTheDocument()
    expect(
      screen.queryByRole('button', { name: '損失ランドスケープを計算する' }),
    ).not.toBeInTheDocument()
  })
})
