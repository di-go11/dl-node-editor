import { z } from 'zod'

import { apiError, apiOk } from '../../application/ports/api-result'
import type { TrainedModelApi } from '../../application/ports/trained-model-api'
import type { TrainingHistory } from '../../entity/trained-model/history'
import type { TrainedModelSummary } from '../../entity/trained-model/trained-model'

import type { ApiClient, HttpErrorMessages } from './api-client'
import { callApi, callApiByStatus } from './api-client'
import { trainingRejectionDetails } from './server-error-code'
import {
  metricsFromJson,
  metricsJsonSchema,
  trainingStatusJsonSchema,
} from './http-training-progress'
import {
  fromRustModelConfig,
  rustModelConfigSchema,
  toRustResumeTrainingRequest,
} from './rust-training-request'

/**
 * TrainedModelApi の HTTP 実装(GET /models、GET /models/{model_id}/config、POST /models/{model_id}/resume、
 * DELETE /models/{model_id})。
 */

const modelSummaryJsonSchema = z.object({
  model_id: z.string().min(1),
  model_name: z.string(),
  created_at: z.string(),
  task_type: z.enum(['segmentation', 'classification']),
  last_run: z.object({
    status: trainingStatusJsonSchema,
    reason: z.string().optional(),
    started_at: z.string(),
    finished_at: z.string().nullable(),
  }),
  completed_epochs: z.number().int().nonnegative(),
  resumable: z.boolean(),
})

const modelSummariesJsonSchema = z.object({
  models: z.array(modelSummaryJsonSchema),
})

function summaryFromJson(json: z.infer<typeof modelSummaryJsonSchema>): TrainedModelSummary {
  return {
    modelId: json.model_id,
    modelName: json.model_name,
    createdAt: json.created_at,
    task: json.task_type,
    lastRun: {
      status: json.last_run.status,
      failureReason: json.last_run.reason ?? null,
      startedAt: json.last_run.started_at,
      finishedAt: json.last_run.finished_at,
    },
    completedEpochs: json.completed_epochs,
    resumable: json.resumable,
  }
}

const startResponseSchema = z.object({
  job_id: z.string().min(1),
})

/** GET /models/{model_id}/history の応答(契約の ModelHistory) */
export const modelHistoryJsonSchema = z.object({
  model_id: z.string().min(1),
  model_name: z.string(),
  runs: z.array(
    z.object({
      job_id: z.string().min(1),
      status: trainingStatusJsonSchema,
      reason: z.string().optional(),
      started_at: z.string(),
      finished_at: z.string().nullable(),
      // 計算精度を足す前のサーバーは返さない。そのころは fp32 しかなかった
      float_precision: z.enum(['fp32', 'bf16']).default('fp32'),
    }),
  ),
  epochs: z.array(
    z.object({
      job_id: z.string().min(1),
      epoch: z.number().int(),
      // NaN・inf・記録なしは null
      train_loss: z.number().nullable(),
      val_loss: z.number().nullable(),
      learning_rate: z.number().nullable(),
      epoch_elapsed_ms: z.number(),
      metrics: metricsJsonSchema.nullable(),
      // 勾配ノルムを足す前のサーバーは返さない
      grad_norm_mean: z.number().nullable().default(null),
      grad_norm_max: z.number().nullable().default(null),
    }),
  ),
})

function historyFromJson(json: z.infer<typeof modelHistoryJsonSchema>): TrainingHistory {
  return {
    modelId: json.model_id,
    modelName: json.model_name,
    runs: json.runs.map((run) => ({
      jobId: run.job_id,
      status: run.status,
      failureReason: run.reason ?? null,
      startedAt: run.started_at,
      finishedAt: run.finished_at,
      floatPrecision: run.float_precision,
    })),
    epochs: json.epochs.map((epoch) => ({
      jobId: epoch.job_id,
      epoch: epoch.epoch,
      trainLoss: epoch.train_loss,
      valLoss: epoch.val_loss,
      learningRate: epoch.learning_rate,
      epochElapsedMs: epoch.epoch_elapsed_ms,
      metrics: epoch.metrics === null ? null : metricsFromJson(epoch.metrics),
      gradNormMean: epoch.grad_norm_mean,
      gradNormMax: epoch.grad_norm_max,
    })),
  }
}

const HISTORY_MESSAGES: HttpErrorMessages = {
  404: '指定されたモデルが見つかりません。',
}

/** 状態コードの説明を、モデルの API の意味にする(既定の説明は学習ジョブ向け) */
const CONFIG_MESSAGES: HttpErrorMessages = {
  404: '指定されたモデルが見つかりません。',
  409: 'このモデルはモデル構造が保存されていないため、再開できません。',
}

const RESUME_MESSAGES: HttpErrorMessages = {
  404: '指定されたモデルが見つかりません。',
  409: '学習を再開できませんでした。実行中の学習がある、checkpoint がない、エポック数が完了済みの数以下、のいずれかです。',
  // 違反の一覧がある 422(設定の値、保存したモデル構造がデータセットに合わない)は、issues に内容が入る
  422: '再開の設定が受け付けられませんでした(optimizer の種類は前回から変えられません)。',
  502: '学習サーバーに接続できません。',
}

const REMOVE_MESSAGES: HttpErrorMessages = {
  400: 'モデルの ID の形が正しくありません。',
  404: '指定されたモデルが見つかりません。すでに削除されている可能性があります。',
  // 重みを先に消し、DB はその後に消す。どこで失敗しても、もう一度送れば最後まで消える
  500: 'モデルを削除できませんでした。もう一度削除すると、残りを消せます。',
  502: '学習サーバーに接続できません。',
}

export function createHttpTrainedModelApi(client: ApiClient): TrainedModelApi {
  return {
    list: () =>
      callApi(
        () => client.GET('/models'),
        modelSummariesJsonSchema,
        (json) => json.models.map(summaryFromJson),
      ),

    getConfig: async (modelId) => {
      const result = await callApi(
        () => client.GET('/models/{model_id}/config', { params: { path: { model_id: modelId } } }),
        rustModelConfigSchema,
        fromRustModelConfig,
        CONFIG_MESSAGES,
      )
      if (!result.ok) return result
      // 形は正しいが、カタログにない種類などで学習設定にできなかった
      if (!result.value.ok) {
        return apiError({ kind: 'invalid-response', message: result.value.message })
      }
      return apiOk(result.value.value)
    },

    resume: async (modelId, settings) => {
      const request = toRustResumeTrainingRequest(settings)
      if (!request.ok) return apiError({ kind: 'invalid-request', message: request.message })
      return callApi(
        () =>
          client.POST('/models/{model_id}/resume', {
            params: { path: { model_id: modelId } },
            body: request.value,
          }),
        startResponseSchema,
        // 応答に状態は含まれない。受理された時点で学習は実行中である
        (json) => ({ jobId: json.job_id, status: 'running' as const }),
        RESUME_MESSAGES,
        // 違反の一覧・原因のコード(色表が読めない)を本文から読む。本文がなければ RESUME_MESSAGES の説明
        trainingRejectionDetails(request.value),
      )
    },

    getHistory: (modelId) =>
      callApi(
        () => client.GET('/models/{model_id}/history', { params: { path: { model_id: modelId } } }),
        modelHistoryJsonSchema,
        historyFromJson,
        HISTORY_MESSAGES,
      ),

    remove: (modelId) =>
      callApiByStatus(
        () => client.DELETE('/models/{model_id}', { params: { path: { model_id: modelId } } }),
        { 204: null },
        REMOVE_MESSAGES,
      ),
  }
}
