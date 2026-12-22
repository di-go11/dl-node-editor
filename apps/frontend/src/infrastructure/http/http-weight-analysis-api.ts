import { z } from 'zod'

import type { WeightAnalysisApi } from '../../application/ports/weight-analysis-api'
import type {
  LossLandscape,
  TrajectoryPoint,
  WeightTrajectory,
} from '../../entity/trained-model/weight-analysis'

import type { ApiClient, ErrorBodyReader, ErrorDetails, HttpErrorMessages } from './api-client'
import { callApi } from './api-client'

/**
 * WeightAnalysisApi の HTTP 実装(GET /models/{model_id}/weight-trajectory、POST /models/{model_id}/loss-landscape)
 */

const pointJsonSchema = z.object({
  epoch: z.number().int().nonnegative(),
  x: z.number(),
  y: z.number(),
  z: z.number(),
})

const trajectoryJsonSchema = z.object({
  node_id: z.string().nullable(),
  center_epoch: z.number().int().nonnegative(),
  parameter_count: z.number().int().nonnegative(),
  points: z.array(pointJsonSchema),
  explained_variance_ratio: z.array(z.number()),
})

const grid = z.array(z.array(z.number()))

const landscapeJsonSchema = z.object({
  node_id: z.string().nullable(),
  center_epoch: z.number().int().nonnegative(),
  parameter_count: z.number().int().nonnegative(),
  direction_kind: z.enum(['pca', 'random']),
  xs: z.array(z.number()),
  ys: z.array(z.number()),
  losses: grid,
  grad_x: grid,
  grad_y: grid,
  trajectory: z.array(pointJsonSchema),
  explained_variance_ratio: z.array(z.number()),
})

/** 409 などの本文 { error, message } */
const errorBodySchema = z.object({
  error: z.enum(['engine_busy', 'analysis_unavailable', 'invalid_request']),
  message: z.string(),
})

const ERROR_PREFIX: Readonly<Record<z.infer<typeof errorBodySchema>['error'], string>> = {
  engine_busy: '学習サーバーが使用中です',
  analysis_unavailable: '解析できません',
  invalid_request: '指定が正しくありません',
}

const detailsFromErrorBody: ErrorBodyReader<ErrorDetails> = (_status, body) => {
  const parsed = errorBodySchema.safeParse(body)
  return parsed.success
    ? { message: `${ERROR_PREFIX[parsed.data.error]}: ${parsed.data.message}` }
    : undefined
}

const MESSAGES: HttpErrorMessages = {
  400: 'モデルの ID の形が正しくありません。',
  404: '指定されたモデルが見つかりません。',
  409: '学習中か、重みのスナップショットがないため解析できません。',
  500: '解析に失敗しました。学習サーバーのログを確認してください。',
  502: '学習サーバーに接続できません。',
}

function pointFromJson(json: z.infer<typeof pointJsonSchema>): TrajectoryPoint {
  return { epoch: json.epoch, x: json.x, y: json.y, z: json.z }
}

function trajectoryFromJson(json: z.infer<typeof trajectoryJsonSchema>): WeightTrajectory {
  return {
    nodeId: json.node_id,
    centerEpoch: json.center_epoch,
    parameterCount: json.parameter_count,
    points: json.points.map(pointFromJson),
    explainedVarianceRatio: json.explained_variance_ratio,
  }
}

function landscapeFromJson(json: z.infer<typeof landscapeJsonSchema>): LossLandscape {
  return {
    nodeId: json.node_id,
    centerEpoch: json.center_epoch,
    parameterCount: json.parameter_count,
    directionKind: json.direction_kind,
    xs: json.xs,
    ys: json.ys,
    losses: json.losses,
    gradX: json.grad_x,
    gradY: json.grad_y,
    trajectory: json.trajectory.map(pointFromJson),
    explainedVarianceRatio: json.explained_variance_ratio,
  }
}

export function createHttpWeightAnalysisApi(client: ApiClient): WeightAnalysisApi {
  return {
    getTrajectory: (modelId, target) =>
      callApi(
        () =>
          client.GET('/models/{model_id}/weight-trajectory', {
            params: {
              path: { model_id: modelId },
              query: {
                ...(target.nodeId === null ? {} : { node_id: target.nodeId }),
                ...(target.centerEpoch === null ? {} : { center_epoch: target.centerEpoch }),
              },
            },
          }),
        trajectoryJsonSchema,
        trajectoryFromJson,
        MESSAGES,
        detailsFromErrorBody,
      ),

    computeLossLandscape: (modelId, target, options) =>
      callApi(
        () =>
          client.POST('/models/{model_id}/loss-landscape', {
            params: { path: { model_id: modelId } },
            body: {
              node_id: target.nodeId,
              center_epoch: target.centerEpoch,
              grid_size: options.gridSize,
              batch_count: options.batchCount,
              range_scale: options.rangeScale,
            },
          }),
        landscapeJsonSchema,
        landscapeFromJson,
        MESSAGES,
        detailsFromErrorBody,
      ),
  }
}
