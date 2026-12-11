import { setupWorker } from 'msw/browser'

import type { MockTrainedModel } from './handlers'
import { MOCK_TRAINED_MODELS, createHandlers } from './handlers'

// 一覧のスクロール時の表示を確かめるため、再開できるモデルを複製して件数を増やす。
// modelId はモックの中で一意のキーなので、複製ごとに変える
const baseModel = MOCK_TRAINED_MODELS[1]
const extraModels: readonly MockTrainedModel[] =
  baseModel === undefined
    ? []
    : Array.from({ length: 30 }, (_, i) => ({
        ...baseModel,
        modelId: `mock-seed-extra-${i}`,
        config: { ...baseModel.config, model_name: `extra-${i}` },
      }))

/**
 * ブラウザでモック API を動かす(開発時、VITE_USE_MOCK=true のとき)。
 *
 * main.tsx から動的 import(`await import(...)`)で読み込む。
 * VITE_USE_MOCK が false のビルドでは、この import を含む分岐ごと取り除かれ、
 * MSW が本番のバンドルに入らない。
 */
export async function startMockWorker(): Promise<void> {
  // 学習済みモデルの一覧を、学習を始めなくても確かめられるよう、初期データを載せておく。
  // 一覧は後に入れたものほど上に並ぶので、水増し分を先に入れて元の初期データを上に出す
  const worker = setupWorker(
    ...createHandlers({ initialModels: [...extraModels, ...MOCK_TRAINED_MODELS] }),
  )
  await worker.start({
    // ハンドラのないリクエスト(Vite が配る JS や CSS など)は、そのまま本物に流す
    onUnhandledFrame: 'bypass',
  })
}
