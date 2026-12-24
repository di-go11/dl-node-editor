import type { GradNormPoint } from '../trained-model/history'
import type { EpochValues, LayerEpochStats, WeightSnapshot } from '../trained-model/layer-stats'

import type { TrainingProgress } from './progress'

/**
 * 進捗で届く層ごとの状態と、スナップショットの積み上げ(進捗画面で学習中から見るため)。
 *
 * エポックの扱いは appendLossPoint と同じ: epoch 0 は描かない、同じエポックは置き換える、エポックの順に保つ。
 * サーバーは更新が重なると最新の状態だけを送るので、エポックが飛ぶことはある(抜けたエポックは学習の記録の画面で見られる)。
 */

function replaceEpoch<T extends { readonly epoch: number }>(
  items: readonly T[],
  item: T,
): readonly T[] {
  return [...items.filter((existing) => existing.epoch !== item.epoch), item].sort(
    (a, b) => a.epoch - b.epoch,
  )
}

/** モデル全体の勾配ノルムのグラフに点を加える。層ごとの状態を送らない古いサーバーでは何もしない */
export function appendGradNormPoint(
  points: readonly GradNormPoint[],
  progress: TrainingProgress,
): readonly GradNormPoint[] {
  if (progress.epoch === 0 || progress.modelStats === null) return points
  return replaceEpoch(points, {
    epoch: progress.epoch,
    mean: progress.modelStats.gradNormMean,
    max: progress.modelStats.gradNormMax,
  })
}

/** ノードごとの値を、エポックの列に加える */
export function appendLayerEpoch(
  epochs: readonly EpochValues<LayerEpochStats>[],
  progress: TrainingProgress,
): readonly EpochValues<LayerEpochStats>[] {
  if (progress.epoch === 0 || progress.modelStats === null) return epochs
  if (progress.modelStats.layers.length === 0) return epochs
  return replaceEpoch(epochs, { epoch: progress.epoch, values: progress.modelStats.layers })
}

/**
 * 保存したスナップショットを一覧に加える。同じエポックは置き換える(再接続で同じエポックが再び届くため)。
 * 初期の重み(エポック 0)は最初のエポックの進捗と一緒に届くので、epoch 0 の進捗かどうかは見ない
 */
export function appendSnapshots(
  snapshots: readonly WeightSnapshot[],
  progress: TrainingProgress,
): readonly WeightSnapshot[] {
  return progress.snapshots.reduce<readonly WeightSnapshot[]>(replaceEpoch, snapshots)
}
