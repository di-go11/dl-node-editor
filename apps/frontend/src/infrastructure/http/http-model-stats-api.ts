import { z } from 'zod'

import { apiOk } from '../../application/ports/api-result'
import type { ModelStatsApi } from '../../application/ports/model-stats-api'
import type {
  ChannelVector,
  EpochValues,
  GraphNodeOutline,
  LayerEpochStats,
  ParameterEpochStats,
  WeightSnapshot,
} from '../../entity/trained-model/layer-stats'

import type { ApiClient, HttpErrorMessages } from './api-client'
import { callApi, callApiByStatus } from './api-client'

/**
 * ModelStatsApi の HTTP 実装(GET /models/{model_id}/layer-stats・parameter-stats・channel-vectors・snapshots、
 * DELETE /models/{model_id}/snapshots。グラフの概要は GET /models/{model_id}/config から読む)。
 */

const value = z.number().nullable()

/** 1 ノードの値(学習の進捗 http-training-progress.ts でも使う) */
export const layerEpochStatsJsonSchema = z.object({
  node_id: z.string(),
  grad_norm_mean: value,
  grad_norm_max: value,
  weight_norm: value,
  update_ratio: value,
  nonfinite_batches: z.number().int().nonnegative(),
  distance_from_init: value,
  cosine_to_init: value,
  distance_from_previous: value,
})

const layerStatsJsonSchema = z.object({
  epochs: z.array(
    z.object({
      epoch: z.number().int(),
      layers: z.array(layerEpochStatsJsonSchema),
    }),
  ),
})

const parameterStatsJsonSchema = z.object({
  epochs: z.array(
    z.object({
      epoch: z.number().int(),
      parameters: z.array(
        z.object({
          node_id: z.string(),
          name: z.string(),
          is_buffer: z.boolean(),
          shape: z.array(z.number().int()),
          numel: z.number().int().nonnegative(),
          l2_norm: value,
          mean: value,
          std: value,
          min: value,
          max: value,
          near_zero_ratio: value,
          histogram: z.array(z.number().int().nonnegative()),
        }),
      ),
    }),
  ),
})

const channelVectorsJsonSchema = z.object({
  epochs: z.array(
    z.object({
      epoch: z.number().int(),
      channels: z.array(
        z.object({
          node_id: z.string(),
          name: z.string(),
          is_buffer: z.boolean(),
          reduction: z.enum(['values', 'out_norm']),
          values: z.array(value),
        }),
      ),
    }),
  ),
})

/** スナップショット 1 つ(学習の進捗でも使う) */
export const weightSnapshotJsonSchema = z.object({
  epoch: z.number().int().nonnegative(),
  is_init: z.boolean(),
  is_fixed: z.boolean(),
  is_best: z.boolean(),
  precision: z.enum(['fp32', 'fp16']),
  bytes: z.number().int().nonnegative(),
})

const snapshotsJsonSchema = z.object({
  snapshots: z.array(weightSnapshotJsonSchema),
  total_bytes: z.number().int().nonnegative(),
})

/**
 * 設定の応答のうち、モデルグラフのノードの種類と入力元だけ。
 * 層のパラメータは読まない(ここでは使わず、層の種類が増えても壊れないように)
 */
const graphOutlineJsonSchema = z.object({
  model_graph: z.object({
    nodes: z.array(
      z.object({
        id: z.string(),
        spec: z.object({ type: z.string() }),
        inputs: z.array(
          z.object({ source: z.object({ node_id: z.string() }).nullable().optional() }),
        ),
      }),
    ),
  }),
})

const MESSAGES: HttpErrorMessages = {
  400: 'モデルの ID の形が正しくありません。',
  404: '指定されたモデルが見つかりません。',
}

const REMOVE_MESSAGES: HttpErrorMessages = {
  ...MESSAGES,
  // ファイルを先に消し、一覧の行はその後に消す。どこで失敗しても、もう一度送れば最後まで消える
  500: 'スナップショットを削除できませんでした。もう一度削除すると、残りを消せます。',
  502: '学習サーバーに接続できません。',
}

export function layerEpochStatsFromJson(
  layer: z.infer<typeof layerEpochStatsJsonSchema>,
): LayerEpochStats {
  return {
    nodeId: layer.node_id,
    gradNormMean: layer.grad_norm_mean,
    gradNormMax: layer.grad_norm_max,
    weightNorm: layer.weight_norm,
    updateRatio: layer.update_ratio,
    nonfiniteBatches: layer.nonfinite_batches,
    distanceFromInit: layer.distance_from_init,
    cosineToInit: layer.cosine_to_init,
    distanceFromPrevious: layer.distance_from_previous,
  }
}

export function weightSnapshotFromJson(
  json: z.infer<typeof weightSnapshotJsonSchema>,
): WeightSnapshot {
  return {
    epoch: json.epoch,
    isInit: json.is_init,
    isFixed: json.is_fixed,
    isBest: json.is_best,
    precision: json.precision,
    bytes: json.bytes,
  }
}

function layerFromJson(
  json: z.infer<typeof layerStatsJsonSchema>,
): readonly EpochValues<LayerEpochStats>[] {
  return json.epochs.map(({ epoch, layers }) => ({
    epoch,
    values: layers.map(layerEpochStatsFromJson),
  }))
}

function parameterFromJson(
  json: z.infer<typeof parameterStatsJsonSchema>,
): readonly EpochValues<ParameterEpochStats>[] {
  return json.epochs.map(({ epoch, parameters }) => ({
    epoch,
    values: parameters.map((p) => ({
      nodeId: p.node_id,
      name: p.name,
      isBuffer: p.is_buffer,
      shape: p.shape,
      numel: p.numel,
      l2Norm: p.l2_norm,
      mean: p.mean,
      std: p.std,
      min: p.min,
      max: p.max,
      nearZeroRatio: p.near_zero_ratio,
      histogram: p.histogram,
    })),
  }))
}

function channelFromJson(
  json: z.infer<typeof channelVectorsJsonSchema>,
): readonly EpochValues<ChannelVector>[] {
  return json.epochs.map(({ epoch, channels }) => ({
    epoch,
    values: channels.map((c) => ({
      nodeId: c.node_id,
      name: c.name,
      isBuffer: c.is_buffer,
      reduction: c.reduction,
      values: c.values,
    })),
  }))
}

function outlineFromJson(
  json: z.infer<typeof graphOutlineJsonSchema>,
): readonly GraphNodeOutline[] {
  return json.model_graph.nodes.map((node) => ({
    id: node.id,
    type: node.spec.type,
    inputIds: node.inputs.flatMap((input) =>
      input.source === null || input.source === undefined ? [] : [input.source.node_id],
    ),
  }))
}

export function createHttpModelStatsApi(client: ApiClient): ModelStatsApi {
  const path = (modelId: string) => ({ path: { model_id: modelId } })
  return {
    getLayerStats: (modelId) =>
      callApi(
        () => client.GET('/models/{model_id}/layer-stats', { params: path(modelId) }),
        layerStatsJsonSchema,
        layerFromJson,
        MESSAGES,
      ),

    getParameterStats: (modelId, nodeId) =>
      callApi(
        () =>
          client.GET('/models/{model_id}/parameter-stats', {
            params: { ...path(modelId), query: { node_id: nodeId } },
          }),
        parameterStatsJsonSchema,
        parameterFromJson,
        MESSAGES,
      ),

    getChannelVectors: (modelId, nodeId) =>
      callApi(
        () =>
          client.GET('/models/{model_id}/channel-vectors', {
            params: { ...path(modelId), query: { node_id: nodeId } },
          }),
        channelVectorsJsonSchema,
        channelFromJson,
        MESSAGES,
      ),

    getSnapshots: (modelId) =>
      callApi(
        () => client.GET('/models/{model_id}/snapshots', { params: path(modelId) }),
        snapshotsJsonSchema,
        (json) => ({
          snapshots: json.snapshots.map(weightSnapshotFromJson),
          totalBytes: json.total_bytes,
        }),
        MESSAGES,
      ),

    removeSnapshots: (modelId) =>
      callApiByStatus(
        () => client.DELETE('/models/{model_id}/snapshots', { params: path(modelId) }),
        { 204: null },
        REMOVE_MESSAGES,
      ),

    getGraphOutline: async (modelId) => {
      const result = await callApi(
        () => client.GET('/models/{model_id}/config', { params: path(modelId) }),
        graphOutlineJsonSchema,
        outlineFromJson,
        MESSAGES,
      )
      // 409 はモデル構造を保存していない古いモデル。グラフなしで(ノードの ID だけで)表示する
      if (!result.ok && result.error.kind === 'http' && result.error.status === 409) {
        return apiOk(null)
      }
      return result
    },
  }
}
