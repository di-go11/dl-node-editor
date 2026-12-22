import { render, screen, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes } from 'react-router'
import { describe, expect, it, vi } from 'vitest'

import { apiOk } from '../../application/ports/api-result'
import type { ModelStatsApi } from '../../application/ports/model-stats-api'
import type { TrainedModelApi } from '../../application/ports/trained-model-api'
import type { HistoryEpoch, TrainingHistory } from '../../entity/trained-model/history'
import type { LayerEpochStats } from '../../entity/trained-model/layer-stats'
import type { TrainingStatus } from '../../entity/training/progress'
import { DependenciesContext } from '../app/dependencies'
import { fakeDependencies } from '../test-utils/fake-dependencies'

import { TrainedModelHistoryPage } from './TrainedModelHistoryPage'

/**
 * 学習の記録の画面のうち、mIoU とクラスごとの IoU の推移のグラフ
 * (issue「mIoU とクラスごとの IoU の推移グラフ」)の出し方を確かめる。
 */

const epoch = (patch: Partial<HistoryEpoch>): HistoryEpoch => ({
  jobId: 'job-1',
  epoch: 1,
  trainLoss: 0.5,
  valLoss: 0.6,
  learningRate: 1e-3,
  epochElapsedMs: 1000,
  metrics: null,
  gradNormMean: null,
  gradNormMax: null,
  ...patch,
})

function renderHistory(
  epochs: readonly HistoryEpoch[],
  options: {
    readonly modelStatsApi?: Partial<ModelStatsApi>
    readonly runStatus?: TrainingStatus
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
        floatPrecision: 'bf16',
      },
    ],
    epochs,
  }
  const defaults = fakeDependencies()
  const trainedModelApi: TrainedModelApi = {
    ...defaults.trainedModelApi,
    getHistory: () => Promise.resolve(apiOk(history)),
  }
  render(
    <DependenciesContext
      value={{
        ...defaults,
        trainedModelApi,
        modelStatsApi: { ...defaults.modelStatsApi, ...options.modelStatsApi },
      }}
    >
      <MemoryRouter initialEntries={['/models/model-1/history']}>
        <Routes>
          <Route path="/models/:modelId/history" element={<TrainedModelHistoryPage />} />
        </Routes>
      </MemoryRouter>
    </DependenciesContext>,
  )
}

describe('学習の回', () => {
  it('run ごとの計算精度を表に出す(再開で変えられるため)', async () => {
    renderHistory([])
    const header = await screen.findByRole('columnheader', { name: '計算精度' })
    expect(header).toBeInTheDocument()
    expect(screen.getByRole('cell', { name: 'bf16' })).toBeInTheDocument()
  })
})

describe('mIoU とクラスごとの IoU の推移', () => {
  it('segmentation の記録では、グラフの見出しと SVG で保存のボタンを出す', async () => {
    renderHistory([
      epoch({
        metrics: {
          kind: 'segmentation',
          pixelAcc: 0.9,
          miou: 0.5,
          fwIou: 0.8,
          meanClassAccuracy: 0.6,
          perClassIou: [0.9, null, 0.3],
          confusionMatrix: null,
        },
      }),
    ])
    const section = await screen.findByRole('region', { name: 'mIoU とクラスごとの IoU の推移' })
    expect(section).toHaveTextContent('SVG で保存')
    expect(screen.getByRole('checkbox', { name: 'クラス 2 の IoU' })).toBeChecked()
  })

  it('classification の記録では accuracy の名前で描く', async () => {
    renderHistory([
      epoch({
        metrics: {
          kind: 'classification',
          accuracy: 0.8,
          macroF1: 0.7,
          perClassAccuracy: [0.9, 0.7],
        },
      }),
    ])
    expect(
      await screen.findByRole('heading', { name: 'accuracy とクラスごとの accuracy の推移' }),
    ).toBeInTheDocument()
  })

  it('メトリクスのない記録では、グラフの代わりに文言を出す', async () => {
    renderHistory([epoch({ epoch: 1 }), epoch({ epoch: 2 })])
    expect(
      await screen.findByText('この学習にはメトリクスの記録がありません。'),
    ).toBeInTheDocument()
    expect(
      screen.queryByRole('heading', { name: 'mIoU とクラスごとの IoU の推移' }),
    ).not.toBeInTheDocument()
    expect(screen.getByRole('heading', { name: 'loss の推移' })).toBeInTheDocument()
  })
})

describe('混同行列', () => {
  const withMatrix = (matrix: number[][]): HistoryEpoch['metrics'] => ({
    kind: 'segmentation',
    pixelAcc: 0.9,
    miou: 0.5,
    fwIou: 0.8,
    meanClassAccuracy: 0.6,
    perClassIou: [0.9, 0.4],
    confusionMatrix: matrix,
  })

  it('開いたときは最後のエポックを選び、エポックを選ぶと切り替わる', async () => {
    const user = userEvent.setup()
    renderHistory([
      epoch({
        epoch: 1,
        metrics: withMatrix([
          [9, 1],
          [6, 4],
        ]),
      }),
      epoch({
        epoch: 2,
        metrics: withMatrix([
          [9, 1],
          [3, 7],
        ]),
      }),
    ])
    const select = await screen.findByRole('combobox', { name: 'エポック' })
    expect(select).toHaveValue('2')
    expect(screen.getByRole('table', { name: '検証データ・エポック 2' })).toHaveTextContent(
      '70.0 %',
    )

    await user.selectOptions(select, '1')
    expect(screen.getByRole('table', { name: '検証データ・エポック 1' })).toHaveTextContent(
      '40.0 %',
    )
  })

  it('混同行列のない記録(このissueより前の学習・分類タスク)では、その旨を出す', async () => {
    renderHistory([
      epoch({ epoch: 1 }),
      epoch({
        epoch: 2,
        metrics: { kind: 'classification', accuracy: 1, macroF1: 1, perClassAccuracy: [1] },
      }),
    ])
    expect(
      await screen.findByText('この学習には混同行列が記録されていません。'),
    ).toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: 'エポック' })).not.toBeInTheDocument()
  })
})

describe('グラフの保存', () => {
  it('グラフごとに SVG と PNG の保存ボタンがある。描く前に押すと保存できない理由を出す', async () => {
    const user = userEvent.setup()
    renderHistory([epoch({ epoch: 1 }), epoch({ epoch: 2 })])
    const lossSection = await screen.findByRole('region', { name: 'loss の推移' })
    expect(within(lossSection).getByRole('button', { name: 'SVG で保存' })).toBeInTheDocument()

    // jsdom はグラフ(recharts の svg)を描かないので、保存できない側の動きを確かめる
    await user.click(within(lossSection).getByRole('button', { name: 'PNG で保存' }))
    expect(screen.getByRole('alert')).toHaveTextContent(
      'グラフがまだ描かれていないため、保存できませんでした。',
    )
  })
})

const layer = (nodeId: string, patch: Partial<LayerEpochStats> = {}): LayerEpochStats => ({
  nodeId,
  gradNormMean: 1e-3,
  gradNormMax: 1e-2,
  weightNorm: 3,
  updateRatio: 1e-3,
  nonfiniteBatches: 0,
  distanceFromInit: 0.1,
  cosineToInit: 0.99,
  distanceFromPrevious: null,
  ...patch,
})

describe('勾配ノルムの推移', () => {
  it('記録があれば、グラフの見出しと保存のボタンを出す', async () => {
    renderHistory([epoch({ gradNormMean: 0.5, gradNormMax: 2 })])
    const section = await screen.findByRole('region', { name: '勾配ノルムの推移' })
    expect(section).toHaveTextContent('SVG で保存')
  })

  it('記録する前の学習では出さない', async () => {
    renderHistory([epoch({})])
    await screen.findByRole('heading', { name: 'loss の推移' })
    expect(screen.queryByRole('heading', { name: '勾配ノルムの推移' })).not.toBeInTheDocument()
  })
})

describe('層ごとの状態', () => {
  const stats = [
    { epoch: 1, values: [layer('conv_1'), layer('bn_1')] },
    { epoch: 2, values: [layer('conv_1', { nonfiniteBatches: 2 }), layer('bn_1')] },
  ]
  const outline = [
    { id: 'conv_1', type: 'conv2d', inputIds: [] },
    { id: 'bn_1', type: 'batch_norm', inputIds: ['conv_1'] },
  ]

  it('ヒートマップをノードの種類付きの名前で描き、NaN / Inf のバッチを警告する', async () => {
    renderHistory([epoch({})], {
      modelStatsApi: {
        getLayerStats: () => Promise.resolve(apiOk(stats)),
        getGraphOutline: () => Promise.resolve(apiOk(outline)),
      },
    })
    const heatmap = await screen.findByRole('img', { name: '勾配ノルム(平均)のヒートマップ' })
    const row = within(heatmap).getByRole('button', { name: /conv2d conv_1/ })
    expect(row).toHaveAttribute('aria-pressed', 'false')
    await userEvent.click(row)
    expect(within(heatmap).getByRole('button', { name: /conv2d conv_1/ })).toHaveAttribute(
      'aria-pressed',
      'true',
    )
    const section = screen.getByRole('region', { name: '層ごとの状態' })
    expect(within(section).getByRole('alert')).toHaveTextContent(
      'conv2d conv_1・エポック 2: 2 バッチ',
    )
  })

  it('記録がなければ、記録を始める前の学習だと伝える', async () => {
    renderHistory([epoch({})])
    expect(await screen.findByText(/この学習には層ごとの記録がありません/)).toBeInTheDocument()
  })

  it('Conv を選ぶと、その出力を受ける BN のパラメータも並べる', async () => {
    const getParameterStats = vi.fn((_modelId: string, nodeId: string) =>
      Promise.resolve(
        apiOk([
          {
            epoch: 1,
            values: [
              {
                nodeId,
                name: 'weight',
                isBuffer: false,
                shape: [4],
                numel: 4,
                l2Norm: 1,
                mean: 0,
                std: 1,
                min: -1,
                max: 1,
                nearZeroRatio: 0,
                histogram: [1, 2, 1],
              },
            ],
          },
        ]),
      ),
    )
    renderHistory([epoch({})], {
      modelStatsApi: {
        getLayerStats: () => Promise.resolve(apiOk(stats)),
        getGraphOutline: () => Promise.resolve(apiOk(outline)),
        getParameterStats,
      },
    })
    const section = await screen.findByRole('region', { name: 'パラメータ' })
    expect(
      await within(section).findByRole('heading', { name: 'batch_norm bn_1' }),
    ).toBeInTheDocument()
    expect(within(section).getByRole('heading', { name: 'conv2d conv_1' })).toBeInTheDocument()
    expect(getParameterStats.mock.calls.map(([, nodeId]) => nodeId).sort()).toEqual([
      'bn_1',
      'conv_1',
    ])
  })
})

describe('スナップショット', () => {
  const list = {
    snapshots: [
      {
        epoch: 0,
        isInit: true,
        isFixed: true,
        isBest: false,
        precision: 'fp32' as const,
        bytes: 2048,
      },
      {
        epoch: 4,
        isInit: false,
        isFixed: true,
        isBest: true,
        precision: 'fp16' as const,
        bytes: 1024,
      },
    ],
    totalBytes: 3072,
  }

  it('一覧と合計を出し、確認してから消すと一覧を読み直す', async () => {
    let current = list
    const removeSnapshots = vi.fn(() => {
      current = { snapshots: [], totalBytes: 0 }
      return Promise.resolve(apiOk(null))
    })
    renderHistory([], {
      modelStatsApi: {
        getSnapshots: () => Promise.resolve(apiOk(current)),
        removeSnapshots,
      },
    })
    const section = await screen.findByRole('region', { name: 'スナップショット' })
    expect(await within(section).findByText('2 個・合計 3.0 KiB')).toBeInTheDocument()
    expect(within(section).getByRole('cell', { name: '固定のエポック / best' })).toBeInTheDocument()

    await userEvent.click(within(section).getByRole('button', { name: 'スナップショットを削除' }))
    expect(removeSnapshots).not.toHaveBeenCalled()
    await userEvent.click(within(section).getByRole('button', { name: '削除する' }))
    expect(removeSnapshots).toHaveBeenCalledWith('model-1')
    expect(
      await within(section).findByText('保存したスナップショットはありません。'),
    ).toBeInTheDocument()
  })

  it('学習中のモデルでは消せない', async () => {
    renderHistory([], {
      runStatus: 'running',
      modelStatsApi: { getSnapshots: () => Promise.resolve(apiOk(list)) },
    })
    const section = await screen.findByRole('region', { name: 'スナップショット' })
    expect(
      await within(section).findByRole('button', { name: 'スナップショットを削除' }),
    ).toBeDisabled()
  })
})

describe('セクションの開閉', () => {
  it('見出しのボタンで閉じると中身を隠し、もう一度押すと出す', async () => {
    const user = userEvent.setup()
    renderHistory([epoch({ epoch: 1 }), epoch({ epoch: 2 })])
    const toggle = await screen.findByRole('button', { name: '学習の回' })
    expect(toggle).toHaveAttribute('aria-expanded', 'true')
    const runs = screen.getByRole('region', { name: '学習の回' })
    expect(within(runs).getByRole('table')).toBeVisible()

    await user.click(toggle)
    expect(toggle).toHaveAttribute('aria-expanded', 'false')
    expect(within(runs).queryByRole('table')).not.toBeInTheDocument()

    await user.click(toggle)
    expect(within(runs).getByRole('table')).toBeVisible()
  })

  it('どのセクションにも開閉のボタンがある', async () => {
    renderHistory([epoch({ epoch: 1 })])
    await screen.findByRole('button', { name: '学習の回' })
    for (const name of ['loss の推移', 'メトリクス', 'スナップショット']) {
      expect(screen.getByRole('button', { name })).toHaveAttribute('aria-expanded', 'true')
    }
  })
})
