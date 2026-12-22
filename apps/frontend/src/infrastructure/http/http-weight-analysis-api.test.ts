// @vitest-environment node
import { afterAll, afterEach, beforeAll, describe, expect, it } from 'vitest'

import { defaultTrainingSettings } from '../../entity/training/training-settings'
import { validSegnetGraph } from '../../entity/validation/test-fixtures'
import { TEST_BASE_URL, createMockServer } from '../mock/server'

import { createApiClient } from './api-client'
import { createHttpModelStatsApi } from './http-model-stats-api'
import { createHttpTrainedModelApi } from './http-trained-model-api'
import { createHttpTrainingApi } from './http-training-api'
import { createHttpWeightAnalysisApi } from './http-weight-analysis-api'

/**
 * 最適化軌跡と損失ランドスケープの HTTP 実装を、MSW のモック API に対して動かして確かめる。
 * モックはスナップショットのエポック(固定のエポック 0・1・2・4・5)で軌跡を作る。
 */

const server = createMockServer({ epochs: 5 })
beforeAll(() => server.listen({ onUnhandledFrame: 'error' }))
afterEach(() => server.resetHandlers())
afterAll(() => server.close())

const client = () => createApiClient(TEST_BASE_URL)

async function trainModel(modelName: string) {
  const started = await createHttpTrainingApi(client()).start(validSegnetGraph(), {
    ...defaultTrainingSettings(),
    modelName,
    datasetId: 'mock-dataset-voc2012',
    device: 'cpu',
    epoch: 5,
  })
  if (!started.ok) throw new Error(started.error.message)
  const list = await createHttpTrainedModelApi(client()).list()
  if (!list.ok) throw new Error(list.error.message)
  const model = list.value.find((summary) => summary.modelName === modelName)
  if (model === undefined) throw new Error('学習したモデルが一覧にありません')
  return model.modelId
}

describe('createHttpWeightAnalysisApi', () => {
  it('軌跡をエポックの順に、中心を原点として読む', async () => {
    const modelId = await trainModel('analysis_trajectory')
    const result = await createHttpWeightAnalysisApi(client()).getTrajectory(modelId, {
      nodeId: null,
      centerEpoch: null,
    })
    if (!result.ok) throw new Error(result.error.message)
    expect(result.value.points.map((p) => p.epoch)).toEqual([0, 1, 2, 4, 5])
    expect(result.value.centerEpoch).toBe(5)
    expect(result.value.points.at(-1)).toMatchObject({ x: 0, y: 0, z: 0 })
    expect(result.value.nodeId).toBeNull()
  })

  it('ノードと中心を指定できる', async () => {
    const modelId = await trainModel('analysis_node')
    const outline = await createHttpModelStatsApi(client()).getGraphOutline(modelId)
    if (!outline.ok) throw new Error(outline.error.message)
    const conv = (outline.value ?? []).find((node) => node.type === 'conv2d')
    if (conv === undefined) throw new Error('conv2d がありません')
    const result = await createHttpWeightAnalysisApi(client()).getTrajectory(modelId, {
      nodeId: conv.id,
      centerEpoch: 2,
    })
    if (!result.ok) throw new Error(result.error.message)
    expect(result.value.nodeId).toBe(conv.id)
    expect(result.value.centerEpoch).toBe(2)
  })

  it('地形は行 = ys、列 = xs の格子で読む', async () => {
    const modelId = await trainModel('analysis_landscape')
    const result = await createHttpWeightAnalysisApi(client()).computeLossLandscape(
      modelId,
      { nodeId: null, centerEpoch: null },
      { gridSize: 5, batchCount: 1, rangeScale: 1 },
    )
    if (!result.ok) throw new Error(result.error.message)
    expect(result.value.directionKind).toBe('pca')
    expect(result.value.xs).toHaveLength(5)
    expect(result.value.losses).toHaveLength(5)
    expect(result.value.losses[0]).toHaveLength(5)
    expect(result.value.trajectory.length).toBeGreaterThan(0)
  })

  it('解析できないときは、サーバーの理由を message に入れる', async () => {
    const modelId = await trainModel('analysis_refused')
    const api = createHttpWeightAnalysisApi(client())
    const unknown = await api.getTrajectory(modelId, { nodeId: 'no_such_node', centerEpoch: null })
    expect(unknown.ok).toBe(false)
    if (unknown.ok) return
    expect(unknown.error.status).toBe(409)
    expect(unknown.error.message).toBe(
      '解析できません: ノード no_such_node は学習するパラメータを持っていません',
    )

    const removed = await createHttpModelStatsApi(client()).removeSnapshots(modelId)
    expect(removed.ok).toBe(true)
    const none = await api.computeLossLandscape(
      modelId,
      { nodeId: null, centerEpoch: null },
      { gridSize: 5, batchCount: 1, rangeScale: 1 },
    )
    expect(none.ok).toBe(false)
    if (none.ok) return
    expect(none.error.message).toContain('スナップショットがありません')
  })

  it('ないモデルは 404', async () => {
    const result = await createHttpWeightAnalysisApi(client()).getTrajectory('no-such-model', {
      nodeId: null,
      centerEpoch: null,
    })
    expect(result.ok).toBe(false)
    if (result.ok) return
    expect(result.error.status).toBe(404)
  })
})
