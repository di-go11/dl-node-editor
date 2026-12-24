// @vitest-environment node
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest'

import type { TrainingSettings } from '../../entity/training/training-settings'
import { defaultTrainingSettings } from '../../entity/training/training-settings'
import { validSegnetGraph } from '../../entity/validation/test-fixtures'
import { TEST_BASE_URL, createMockServer } from '../mock/server'

import { createApiClient } from './api-client'
import { createHttpModelStatsApi } from './http-model-stats-api'
import { createHttpTrainedModelApi } from './http-trained-model-api'
import { createHttpTrainingApi } from './http-training-api'

/**
 * 層ごとの記録・スナップショットの HTTP 実装を、MSW のモック API に対して動かして確かめる。
 * モックは学習したモデルのグラフから、パラメータを持つノードの記録を作る。
 */

const server = createMockServer({ epochs: 5 })
beforeAll(() => server.listen({ onUnhandledFrame: 'error' }))
afterEach(() => server.resetHandlers())
afterAll(() => server.close())

const client = () => createApiClient(TEST_BASE_URL)

async function trainModel(modelName: string, patch: Partial<TrainingSettings> = {}) {
  const settings: TrainingSettings = {
    ...defaultTrainingSettings(),
    modelName,
    datasetId: 'mock-dataset-voc2012',
    device: 'cpu',
    epoch: 5,
    ...patch,
  }
  const started = await createHttpTrainingApi(client()).start(validSegnetGraph(), settings)
  if (!started.ok) throw new Error(started.error.message)
  const list = await createHttpTrainedModelApi(client()).list()
  if (!list.ok) throw new Error(list.error.message)
  const model = list.value.find((summary) => summary.modelName === modelName)
  if (model === undefined) throw new Error('学習したモデルが一覧にありません')
  return model.modelId
}

describe('createHttpModelStatsApi', () => {
  it('層ごとの記録をエポックの順に、エンティティの形で読む', async () => {
    const modelId = await trainModel('stats_layers')
    const result = await createHttpModelStatsApi(client()).getLayerStats(modelId)
    if (!result.ok) throw new Error(result.error.message)
    expect(result.value.map((e) => e.epoch)).toEqual([1, 2, 3, 4, 5])
    const first = result.value[0]?.values[0]
    expect(first).toMatchObject({ nonfiniteBatches: 0, distanceFromPrevious: null })
    expect(typeof first?.gradNormMean).toBe('number')
  })

  it('グラフの概要はノードの種類と入力元を読む', async () => {
    const modelId = await trainModel('stats_outline')
    const result = await createHttpModelStatsApi(client()).getGraphOutline(modelId)
    if (!result.ok) throw new Error(result.error.message)
    const outline = result.value ?? []
    const conv = outline.find((node) => node.type === 'conv2d')
    expect(conv).toBeDefined()
    expect(outline.some((node) => node.inputIds.length > 0)).toBe(true)
  })

  it('パラメータとチャネルのベクトルを 1 ノード分読む', async () => {
    const modelId = await trainModel('stats_params')
    const api = createHttpModelStatsApi(client())
    const layers = await api.getLayerStats(modelId)
    if (!layers.ok) throw new Error(layers.error.message)
    const nodeId = layers.value[0]?.values[0]?.nodeId ?? ''

    const params = await api.getParameterStats(modelId, nodeId)
    const channels = await api.getChannelVectors(modelId, nodeId)
    if (!params.ok || !channels.ok) throw new Error('読めませんでした')
    expect(params.value[0]?.values.every((p) => p.nodeId === nodeId)).toBe(true)
    expect(params.value[0]?.values[0]?.histogram).toHaveLength(32)
    expect(channels.value[0]?.values[0]?.values.length).toBeGreaterThan(0)
  })

  it('スナップショットは固定のエポック(0・2 の累乗・最終)で、消すと空になる', async () => {
    const modelId = await trainModel('stats_snapshots', {
      snapshot: { policy: 'fixed', precision: 'fp16', bestMinInterval: 5 },
    })
    const api = createHttpModelStatsApi(client())
    const before = await api.getSnapshots(modelId)
    if (!before.ok) throw new Error(before.error.message)
    expect(before.value.snapshots.map((s) => s.epoch)).toEqual([0, 1, 2, 4, 5])
    expect(before.value.snapshots[0]).toMatchObject({ isInit: true, precision: 'fp32' })
    expect(before.value.snapshots[1]?.precision).toBe('fp16')

    expect(await api.removeSnapshots(modelId)).toEqual({ ok: true, value: null })
    const after = await api.getSnapshots(modelId)
    expect(after).toEqual({ ok: true, value: { snapshots: [], totalBytes: 0 } })
  })

  it('ないモデルは 404 の説明にする', async () => {
    const result = await createHttpModelStatsApi(client()).getLayerStats('no-such-model')
    expect(result).toMatchObject({
      ok: false,
      error: { kind: 'http', status: 404, message: '指定されたモデルが見つかりません。' },
    })
  })
})
