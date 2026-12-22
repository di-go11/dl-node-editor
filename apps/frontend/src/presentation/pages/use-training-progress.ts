import { useCallback, useEffect, useState } from 'react'

import type { ProgressProblem } from '../../application/ports/training-api'
import { finishRun } from '../../application/run-state/run-state'
import type { GradNormPoint } from '../../entity/trained-model/history'
import type {
  EpochValues,
  LayerEpochStats,
  WeightSnapshot,
} from '../../entity/trained-model/layer-stats'
import type { MetricPoint } from '../../entity/training/metric-points'
import { appendMetricPoint } from '../../entity/training/metric-points'
import type { LearningRatePoint, LossPoint, TrainingProgress } from '../../entity/training/progress'
import {
  appendLearningRatePoint,
  appendLossPoint,
  isTerminalStatus,
} from '../../entity/training/progress'
import {
  appendGradNormPoint,
  appendLayerEpoch,
  appendSnapshots,
} from '../../entity/training/progress-stats'
import { useDependencies } from '../app/dependencies'
import { useEditorStoreApi } from '../stores/editor-store-context'

/**
 * 進捗画面の状態。学習の進捗の受信と、停止の要求をつなぐ(指示書 4.6)。
 *
 * 受信の開始と終了は useEffect に置く。画面を離れると(job_id が変わっても)受信を閉じるので、
 * 見ていない学習の接続が残らない。
 *
 * 学習が終わったら、状態機械を running から editing に戻す(再チェックできるようにする)。
 */

export type TrainingProgressView = {
  /** 最後に受け取った進捗(まだ何も届いていなければ null) */
  readonly latest: TrainingProgress | null
  readonly lossPoints: readonly LossPoint[]
  /** エポックごとの学習率(学習エンジンから届いた値をそのまま描く) */
  readonly learningRatePoints: readonly LearningRatePoint[]
  /** エポックごとの mIoU(分類は accuracy)とクラスごとの値 */
  readonly metricPoints: readonly MetricPoint[]
  /** エポックごとのモデル全体の勾配ノルム(層ごとの状態を送らない古いサーバーでは空) */
  readonly gradNormPoints: readonly GradNormPoint[]
  /** エポックごとの、ノードごとの値 */
  readonly layerEpochs: readonly EpochValues<LayerEpochStats>[]
  /** これまでに保存した重みのスナップショット(エポックの順) */
  readonly snapshots: readonly WeightSnapshot[]
  readonly problem: ProgressProblem | null
  /** 学習が終わったか、もう進捗が届かない。これ以上の変化を待たなくてよい */
  readonly ended: boolean
  /** 停止を要求して、まだ止まっていない */
  readonly stopping: boolean
  readonly stopError: string | null
  readonly stop: () => Promise<void>
}

export function useTrainingProgress(jobId: string): TrainingProgressView {
  const { trainingApi } = useDependencies()
  const store = useEditorStoreApi()
  const [latest, setLatest] = useState<TrainingProgress | null>(null)
  const [lossPoints, setLossPoints] = useState<readonly LossPoint[]>([])
  const [learningRatePoints, setLearningRatePoints] = useState<readonly LearningRatePoint[]>([])
  const [metricPoints, setMetricPoints] = useState<readonly MetricPoint[]>([])
  const [gradNormPoints, setGradNormPoints] = useState<readonly GradNormPoint[]>([])
  const [layerEpochs, setLayerEpochs] = useState<readonly EpochValues<LayerEpochStats>[]>([])
  const [snapshots, setSnapshots] = useState<readonly WeightSnapshot[]>([])
  const [problem, setProblem] = useState<ProgressProblem | null>(null)
  const [stopRequested, setStopRequested] = useState(false)
  const [stopError, setStopError] = useState<string | null>(null)

  useEffect(
    () =>
      trainingApi.subscribeProgress(jobId, {
        onProgress: (progress) => {
          setLatest(progress)
          setLossPoints((points) => appendLossPoint(points, progress))
          setLearningRatePoints((points) => appendLearningRatePoint(points, progress))
          setMetricPoints((points) => appendMetricPoint(points, progress))
          setGradNormPoints((points) => appendGradNormPoint(points, progress))
          setLayerEpochs((epochs) => appendLayerEpoch(epochs, progress))
          setSnapshots((list) => appendSnapshots(list, progress))
          setProblem(null)
          if (isTerminalStatus(progress.status)) {
            const state = store.getState()
            state.setRunState(finishRun(state.runState))
          }
        },
        onProblem: setProblem,
      }),
    [trainingApi, store, jobId],
  )

  const stop = useCallback(async () => {
    setStopRequested(true)
    setStopError(null)
    const result = await trainingApi.stop(jobId)
    if (!result.ok) {
      setStopRequested(false)
      setStopError(result.error.message)
    }
  }, [trainingApi, jobId])

  const finished = latest !== null && isTerminalStatus(latest.status)

  return {
    latest,
    lossPoints,
    learningRatePoints,
    metricPoints,
    gradNormPoints,
    layerEpochs,
    snapshots,
    problem,
    ended: finished || problem?.retrying === false,
    stopping: stopRequested && !finished,
    stopError,
    stop,
  }
}
