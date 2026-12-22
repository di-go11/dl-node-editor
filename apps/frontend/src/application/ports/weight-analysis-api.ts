import type {
  AnalysisTarget,
  LossLandscape,
  LossLandscapeOptions,
  WeightTrajectory,
} from '../../entity/trained-model/weight-analysis'

import type { ApiResult } from './api-result'

/**
 * 最適化軌跡と損失ランドスケープ(契約の /models/{model_id}/weight-trajectory と /loss-landscape)。
 * docs/issues/2026-12-22/最適化軌跡と損失ランドスケープ.md
 *
 * 学習の実行中・ほかの解析の実行中、スナップショットがないときは失敗(409)になり、
 * error.message にサーバーの理由が入る。
 */
export type WeightAnalysisApi = {
  getTrajectory(modelId: string, target: AnalysisTarget): Promise<ApiResult<WeightTrajectory>>
  /** 格子の点ごとに forward と backward を回すので、数十秒〜数分かかる */
  computeLossLandscape(
    modelId: string,
    target: AnalysisTarget,
    options: LossLandscapeOptions,
  ): Promise<ApiResult<LossLandscape>>
}
