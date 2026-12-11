import { render, screen } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { MemoryRouter, Route, Routes, useParams } from 'react-router'
import { describe, expect, it, vi } from 'vitest'

import { apiError, apiOk } from '../../application/ports/api-result'
import type { TrainedModelApi } from '../../application/ports/trained-model-api'
import type { TrainedModelSummary } from '../../entity/trained-model/trained-model'
import type { TrainingSettings } from '../../entity/training/training-settings'
import { defaultTrainingSettings } from '../../entity/training/training-settings'
import { DependenciesContext } from '../app/dependencies'
import { fakeDependencies } from '../test-utils/fake-dependencies'

import { TrainedModelListPage } from './TrainedModelListPage'
import { TrainedModelDetailPage } from './TrainedModelDetailPage'

/**
 * 学習再開の 2 画面(issue doc 作業 7)を、偽物の TrainedModelApi で描いて確かめる。
 *   - 一覧から再開できるモデルを選べる
 *   - 再開の設定画面は、変えられない欄を外し、epoch が完了済み以下なら再開できない
 *   - 再開できたら進捗画面に移る
 */

const summary: TrainedModelSummary = {
  modelId: 'model-1',
  modelName: 'segnet',
  createdAt: '2026-11-01T00:00:00Z',
  task: 'segmentation',
  lastRun: {
    status: 'stopped',
    failureReason: null,
    startedAt: '2026-11-02T00:00:00Z',
    finishedAt: '2026-11-02T01:00:00Z',
  },
  completedEpochs: 5,
  resumable: true,
}

const savedSettings: TrainingSettings = {
  ...defaultTrainingSettings(),
  modelName: 'segnet',
  device: 'cpu',
  epoch: 10,
}

function ProgressStub() {
  const { jobId } = useParams()
  return <h1>進捗 {jobId}</h1>
}

function renderAt(path: string, api: Partial<TrainedModelApi> = {}) {
  const resume = vi.fn<TrainedModelApi['resume']>(() =>
    Promise.resolve(apiOk({ jobId: 'job-3', status: 'running' as const })),
  )
  const trainedModelApi: TrainedModelApi = {
    list: () => Promise.resolve(apiOk([summary])),
    getConfig: () => Promise.resolve(apiOk(savedSettings)),
    getHistory: (modelId) =>
      Promise.resolve(apiOk({ modelId, modelName: 'model', runs: [], epochs: [] })),
    resume,
    remove: () => Promise.resolve(apiOk(null)),
    ...api,
  }
  render(
    <DependenciesContext value={fakeDependencies({ trainedModelApi })}>
      <MemoryRouter initialEntries={[path]}>
        <Routes>
          <Route path="/models" element={<TrainedModelListPage />} />
          <Route path="/models/:modelId" element={<TrainedModelDetailPage />} />
          <Route path="/progress/:jobId" element={<ProgressStub />} />
        </Routes>
      </MemoryRouter>
    </DependenciesContext>,
  )
  return { resume }
}

const resumeButton = () => screen.getByRole('button', { name: '学習再開' })

describe('学習済みモデルの一覧', () => {
  it('学習済みモデルを並べ、選ぶと詳細画面へ移る', async () => {
    renderAt('/models')
    const table = await screen.findByRole('table', { name: '学習済みモデル' })
    expect(table).toHaveTextContent('segnet')
    expect(table).toHaveTextContent('セグメンテーション')
    expect(table).toHaveTextContent('停止')

    await userEvent.click(screen.getByRole('link', { name: 'パラメータ一覧&学習再開' }))
    expect(await screen.findByRole('heading', { name: '学習再開: segnet' })).toBeInTheDocument()
  })

  it('モデル構造がないモデルは再開できない', async () => {
    renderAt('/models', {
      list: () => Promise.resolve(apiOk([{ ...summary, resumable: false }])),
    })
    expect(await screen.findByText('再開できません')).toBeInTheDocument()
    expect(screen.queryByRole('link', { name: '再開' })).not.toBeInTheDocument()
  })
})

describe('学習再開の設定', () => {
  it('変えられない欄(モデル名・seed・データ)を出さず、optimizer の種類は選べない', async () => {
    renderAt('/models/model-1')
    await screen.findByRole('heading', { name: '学習再開: segnet' })

    expect(screen.queryByRole('textbox', { name: /モデル名/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('checkbox', { name: /乱数シード/ })).not.toBeInTheDocument()
    expect(screen.queryByRole('combobox', { name: 'タスクの種類' })).not.toBeInTheDocument()
    expect(screen.getByRole('combobox', { name: 'optimizerの種類' })).toBeDisabled()
    // 変えられる欄は出す
    expect(screen.getByRole('combobox', { name: 'lossの種類' })).toBeEnabled()
  })

  it('epoch が完了済みのエポック数以下なら、理由を出して再開できない', async () => {
    renderAt('/models/model-1', {
      getConfig: () => Promise.resolve(apiOk({ ...savedSettings, epoch: 5 })),
    })
    await screen.findByRole('heading', { name: '学習再開: segnet' })

    expect(screen.getByText(/6 以上にしてください/)).toBeInTheDocument()
    expect(resumeButton()).toBeDisabled()
  })

  it('再開できたら、進捗画面へ移る', async () => {
    const { resume } = renderAt('/models/model-1')
    await screen.findByRole('heading', { name: '学習再開: segnet' })

    await userEvent.click(resumeButton())

    expect(await screen.findByRole('heading', { name: '進捗 job-3' })).toBeInTheDocument()
    expect(resume).toHaveBeenCalledWith('model-1', savedSettings)
  })
})

describe('学習済みモデルの削除', () => {
  /** 一覧に summary 1 件を出し、remove で消えたら空を返す偽物 */
  function removableApi(
    removeResult: ReturnType<TrainedModelApi['remove']> = Promise.resolve(apiOk(null)),
  ) {
    let models: readonly TrainedModelSummary[] = [summary]
    const remove = vi.fn<TrainedModelApi['remove']>(async () => {
      const result = await removeResult
      if (result.ok) models = []
      return result
    })
    const list = vi.fn<TrainedModelApi['list']>(() => Promise.resolve(apiOk(models)))
    return { list, remove }
  }

  it('確認で消えるもの(重みと学習の記録)を示し、削除したら一覧を読み直す', async () => {
    const api = removableApi()
    renderAt('/models', api)
    await userEvent.click(await screen.findByRole('button', { name: 'segnet を削除' }))

    const dialog = screen.getByRole('alertdialog', { name: 'モデル「segnet」を削除しますか?' })
    expect(dialog).toHaveTextContent('重みファイル')
    expect(dialog).toHaveTextContent('学習の記録')
    expect(api.remove).not.toHaveBeenCalled()

    await userEvent.click(screen.getByRole('button', { name: '削除する' }))
    expect(api.remove).toHaveBeenCalledWith('model-1')
    expect(await screen.findByText(/学習済みのモデルはまだありません/)).toBeInTheDocument()
    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    expect(api.list).toHaveBeenCalledTimes(2)
  })

  it('キャンセルすると消さない', async () => {
    const api = removableApi()
    renderAt('/models', api)
    await userEvent.click(await screen.findByRole('button', { name: 'segnet を削除' }))
    await userEvent.click(screen.getByRole('button', { name: 'キャンセル' }))

    expect(screen.queryByRole('alertdialog')).not.toBeInTheDocument()
    expect(api.remove).not.toHaveBeenCalled()
  })

  it('失敗したら理由を出し、確認を開いたままにする(もう一度押せる)', async () => {
    const api = removableApi(
      Promise.resolve(
        apiError({ kind: 'http', status: 500, message: 'もう一度削除すると、残りを消せます。' }),
      ),
    )
    renderAt('/models', api)
    await userEvent.click(await screen.findByRole('button', { name: 'segnet を削除' }))
    await userEvent.click(screen.getByRole('button', { name: '削除する' }))

    expect(await screen.findByRole('alert')).toHaveTextContent('もう一度削除すると')
    expect(screen.getByRole('button', { name: '削除する' })).toBeEnabled()
  })

  it('学習中のモデルは削除ボタンを押せず、理由を出す', async () => {
    renderAt('/models', {
      list: () =>
        Promise.resolve(
          apiOk([
            { ...summary, lastRun: { ...summary.lastRun, status: 'running', finishedAt: null } },
          ]),
        ),
    })
    const button = await screen.findByRole('button', { name: 'segnet を削除' })
    expect(button).toBeDisabled()
    expect(button).toHaveAccessibleDescription('学習中のため削除できません')
  })
})
