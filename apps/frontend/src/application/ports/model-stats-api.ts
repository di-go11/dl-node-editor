import type {
  ChannelVector,
  EpochValues,
  GraphNodeOutline,
  LayerEpochStats,
  ParameterEpochStats,
  WeightSnapshotList,
} from '../../entity/trained-model/layer-stats'

import type { ApiResult } from './api-result'

/**
 * 学習済みモデルの層ごとの学習の状態と、重みのスナップショット(契約の /models/{model_id}/layer-stats など)。
 * 学習の記録の画面の「層ごとの状態」「パラメータ」「スナップショット」で使う。
 * docs/issues/2026-12-16/層ごとの勾配ノルムと重みのノルムの記録.md
 */
export type ModelStatsApi = {
  /** (A) 全エポック・全ノード */
  getLayerStats(modelId: string): Promise<ApiResult<readonly EpochValues<LayerEpochStats>[]>>
  /** (B) 1 ノード分 */
  getParameterStats(
    modelId: string,
    nodeId: string,
  ): Promise<ApiResult<readonly EpochValues<ParameterEpochStats>[]>>
  /** (C) 1 ノード分 */
  getChannelVectors(
    modelId: string,
    nodeId: string,
  ): Promise<ApiResult<readonly EpochValues<ChannelVector>[]>>
  /** (D) 一覧と合計の大きさ */
  getSnapshots(modelId: string): Promise<ApiResult<WeightSnapshotList>>
  /**
   * スナップショットのファイルと一覧を消す(best / last の重みと、層ごとの記録は残る)。
   * 学習中かはサーバーが判定しないので、呼ぶ側(画面)が学習中のモデルでは呼ばないようにする
   */
  removeSnapshots(modelId: string): Promise<ApiResult<null>>
  /**
   * モデルグラフのノードの種類と入力元(表示名と、Conv の直後の BN を組にするのに使う)。
   * モデル構造を保存していない古いモデルでは null
   */
  getGraphOutline(modelId: string): Promise<ApiResult<readonly GraphNodeOutline[] | null>>
}
