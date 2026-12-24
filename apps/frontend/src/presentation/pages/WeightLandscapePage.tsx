import { useEffect, useMemo, useState } from 'react'
import { Link, useParams } from 'react-router'

import type { GraphNodeOutline } from '../../entity/trained-model/layer-stats'
import { layerNodeIds, nodeLabel } from '../../entity/trained-model/layer-stats'
import type {
  AnalysisTarget,
  LossLandscape,
  LossLandscapeOptions,
  WeightTrajectory,
} from '../../entity/trained-model/weight-analysis'
import {
  DEFAULT_LANDSCAPE_OPTIONS,
  LANDSCAPE_LIMITS,
  landscapeOptionsError,
  landscapePointCount,
} from '../../entity/trained-model/weight-analysis'
import { useDependencies } from '../app/dependencies'
import { safeFileName } from '../components/history/export-files'
import { LandscapeView } from '../components/weight-landscape/LandscapeView'
import { TrajectoryView } from '../components/weight-landscape/TrajectoryView'
import landscapeStyles from '../components/weight-landscape/WeightLandscape.module.css'

import styles from './TrainedModelPage.module.css'

/**
 * 最適化軌跡と損失ランドスケープ(/models/:modelId/landscape。docs/issues/2026-12-22/最適化軌跡と損失ランドスケープ.md)。
 *   (B) 軌跡: 保存したスナップショットを主成分分析で 3 次元に落とし、重みがどう動いてきたかを見る
 *   (A) 地形: 中心のスナップショットのまわりの loss と、下り坂の向き(−∇L)を見る
 * どちらもモデル全体か、ノード 1 つのパラメータだけを対象にできる。ノードごとに地形を比べると、
 * 動かしても loss がほとんど変わらない(平らな)ノード=効いていないノードの候補が分かる。
 */
export function WeightLandscapePage() {
  const { modelId } = useParams()
  if (modelId === undefined) return null
  return <WeightLandscapeContent modelId={modelId} />
}

type Context = {
  readonly modelName: string
  readonly running: boolean
  readonly epochs: readonly number[]
  readonly nodeIds: readonly string[]
  readonly outline: readonly GraphNodeOutline[] | null
}

type Loadable<T> =
  | { readonly status: 'idle' }
  | { readonly status: 'loading' }
  | { readonly status: 'ready'; readonly value: T }
  | { readonly status: 'error'; readonly message: string }

type Keyed<T> = { readonly key: string; readonly state: Loadable<T> }

const WHOLE_MODEL = ''

function WeightLandscapeContent({ modelId }: { readonly modelId: string }) {
  const { trainedModelApi, modelStatsApi, weightAnalysisApi } = useDependencies()
  const [context, setContext] = useState<Loadable<Context>>({ status: 'loading' })
  const [nodeId, setNodeId] = useState(WHOLE_MODEL)
  const [centerEpoch, setCenterEpoch] = useState<number | null>(null)
  // 結果は求めたときの対象(key)と一緒に持ち、対象を変えたら古い結果を出さない
  const [trajectoryResult, setTrajectoryResult] = useState<Keyed<WeightTrajectory> | null>(null)
  const [landscapeResult, setLandscapeResult] = useState<Keyed<LossLandscape> | null>(null)
  const [options, setOptions] = useState<LossLandscapeOptions>(DEFAULT_LANDSCAPE_OPTIONS)

  // モデル名・学習中か・スナップショットのエポック・ノードの一覧
  useEffect(() => {
    let cancelled = false
    void Promise.all([
      trainedModelApi.getHistory(modelId),
      modelStatsApi.getSnapshots(modelId),
      modelStatsApi.getLayerStats(modelId),
      modelStatsApi.getGraphOutline(modelId),
    ]).then(([history, snapshots, layers, outline]) => {
      if (cancelled) return
      if (!history.ok) {
        setContext({
          status: 'error',
          message: `モデルを読み込めませんでした: ${history.error.message}`,
        })
        return
      }
      if (!snapshots.ok) {
        setContext({
          status: 'error',
          message: `スナップショットの一覧を読み込めませんでした: ${snapshots.error.message}`,
        })
        return
      }
      const outlineValue = outline.ok ? outline.value : null
      // パラメータを持つノード(層ごとの記録にあるもの)。記録がなければグラフのノードをすべて出す
      const recorded = layers.ok ? layerNodeIds(layers.value) : []
      const nodeIds = recorded.length > 0 ? recorded : (outlineValue ?? []).map((node) => node.id)
      setContext({
        status: 'ready',
        value: {
          modelName: history.value.modelName,
          running: history.value.runs.some((run) => run.status === 'running'),
          epochs: snapshots.value.snapshots.map((s) => s.epoch),
          nodeIds,
          outline: outlineValue,
        },
      })
    })
    return () => {
      cancelled = true
    }
  }, [trainedModelApi, modelStatsApi, modelId])

  const target: AnalysisTarget = useMemo(
    () => ({ nodeId: nodeId === WHOLE_MODEL ? null : nodeId, centerEpoch }),
    [nodeId, centerEpoch],
  )
  const ready = context.status === 'ready' ? context.value : null
  const canAnalyze = ready !== null && ready.epochs.length > 0 && !ready.running
  const targetKey = `${nodeId}|${String(centerEpoch)}`

  // 対象・中心を変えたら軌跡を求め直す(地形は重いので、押したときだけ計算する)
  useEffect(() => {
    if (!canAnalyze) return
    let cancelled = false
    void weightAnalysisApi.getTrajectory(modelId, target).then((result) => {
      if (cancelled) return
      setTrajectoryResult({
        key: targetKey,
        state: result.ok
          ? { status: 'ready', value: result.value }
          : {
              status: 'error',
              message: `最適化軌跡を求められませんでした: ${result.error.message}`,
            },
      })
    })
    return () => {
      cancelled = true
    }
  }, [weightAnalysisApi, modelId, target, targetKey, canAnalyze])

  const trajectory: Loadable<WeightTrajectory> =
    trajectoryResult?.key === targetKey
      ? trajectoryResult.state
      : canAnalyze
        ? { status: 'loading' }
        : { status: 'idle' }
  const landscape: Loadable<LossLandscape> =
    landscapeResult?.key === targetKey ? landscapeResult.state : { status: 'idle' }

  const computeLandscape = async () => {
    const key = targetKey
    setLandscapeResult({ key, state: { status: 'loading' } })
    const result = await weightAnalysisApi.computeLossLandscape(modelId, target, options)
    setLandscapeResult({
      key,
      state: result.ok
        ? { status: 'ready', value: result.value }
        : {
            status: 'error',
            message: `損失ランドスケープを求められませんでした: ${result.error.message}`,
          },
    })
  }

  const optionsError = landscapeOptionsError(options)
  const fileBase =
    ready === null
      ? 'model'
      : safeFileName(nodeId === WHOLE_MODEL ? ready.modelName : `${ready.modelName}_${nodeId}`)

  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <Link to={`/models/${modelId}/history`} className={styles.back}>
          ← 学習の記録
        </Link>
        <h1 className={styles.title}>
          最適化軌跡と損失ランドスケープ{ready === null ? '' : `: ${ready.modelName}`}
        </h1>
      </header>
      <main className={styles.main}>
        {context.status === 'loading' ? <p role="status">読み込んでいます…</p> : null}
        {context.status === 'error' ? (
          <p role="alert" className={landscapeStyles.error}>
            {context.message}
          </p>
        ) : null}
        {ready === null ? null : ready.epochs.length === 0 ? (
          <p className={landscapeStyles.muted}>
            このモデルには重みのスナップショットがありません。学習の設定で「重みのスナップショット」を保存するようにして学習すると、ここで解析できます。
          </p>
        ) : (
          <>
            {ready.running ? (
              <p role="alert" className={landscapeStyles.error}>
                このモデルは学習中です。学習が終わってから解析してください(学習と GPU
                を取り合わないため)。
              </p>
            ) : null}
            <div className={landscapeStyles.controls}>
              <label>
                対象
                <select value={nodeId} onChange={(e) => setNodeId(e.target.value)}>
                  <option value={WHOLE_MODEL}>モデル全体</option>
                  {ready.nodeIds.map((id) => (
                    <option key={id} value={id}>
                      {nodeLabel(id, ready.outline)}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                中心のスナップショット
                <select
                  value={centerEpoch === null ? '' : String(centerEpoch)}
                  onChange={(e) =>
                    setCenterEpoch(e.target.value === '' ? null : Number(e.target.value))
                  }
                >
                  <option value="">最後(epoch {ready.epochs.at(-1)})</option>
                  {ready.epochs.map((epoch) => (
                    <option key={epoch} value={epoch}>
                      epoch {epoch}
                    </option>
                  ))}
                </select>
              </label>
            </div>

            <section className={landscapeStyles.section} aria-label="最適化軌跡">
              <h2>最適化軌跡(パラメータ空間の主成分への射影)</h2>
              <p className={landscapeStyles.lead}>
                保存したスナップショットの重みを、中心のスナップショットからの差分の主成分(PC1〜PC3)に射影したものです。
                点はエポック、コーンは次のスナップショットへ動いた向きです。ノードを選ぶと、そのノードのパラメータだけで求めます。
              </p>
              {trajectory.status === 'loading' ? (
                <p role="status">最適化軌跡を求めています…</p>
              ) : null}
              {trajectory.status === 'error' ? (
                <p role="alert" className={landscapeStyles.error}>
                  {trajectory.message}
                </p>
              ) : null}
              {trajectory.status === 'ready' ? (
                <TrajectoryView trajectory={trajectory.value} fileBase={fileBase} />
              ) : null}
            </section>

            <section className={landscapeStyles.section} aria-label="損失ランドスケープ">
              <h2>損失ランドスケープ</h2>
              <p className={landscapeStyles.lead}>
                中心のスナップショットの重みを PC1・PC2 の向きに動かしたときの、検証データの loss
                です。 矢印は −∇L(loss
                が下がる向き)をこの面に射影したもので、学習の軌跡も重ねます。ノードを選ぶと、そのノードの重みだけを動かします。
                端の loss
                が中心とほとんど変わらない(平らな)ノードは、重みを動かしても結果が変わらない=効いていない候補です
                (広さはノードごとの軌跡の広がりに合わせているので、比べるときは「端の loss ÷ 中心の
                loss」を見てください)。
              </p>
              <div className={landscapeStyles.controls}>
                <label>
                  格子の点の数(一辺)
                  <input
                    type="number"
                    min={LANDSCAPE_LIMITS.gridSize.min}
                    max={LANDSCAPE_LIMITS.gridSize.max}
                    step={2}
                    value={options.gridSize}
                    onChange={(e) => setOptions({ ...options, gridSize: Number(e.target.value) })}
                  />
                </label>
                <label>
                  検証データのバッチの数
                  <input
                    type="number"
                    min={LANDSCAPE_LIMITS.batchCount.min}
                    max={LANDSCAPE_LIMITS.batchCount.max}
                    value={options.batchCount}
                    onChange={(e) => setOptions({ ...options, batchCount: Number(e.target.value) })}
                  />
                </label>
                <label>
                  範囲(軌跡の広がりの何倍か)
                  <input
                    type="number"
                    min={LANDSCAPE_LIMITS.rangeScale.min}
                    max={LANDSCAPE_LIMITS.rangeScale.max}
                    step={0.25}
                    value={options.rangeScale}
                    onChange={(e) => setOptions({ ...options, rangeScale: Number(e.target.value) })}
                  />
                </label>
                <button
                  type="button"
                  className={landscapeStyles.primary}
                  disabled={!canAnalyze || optionsError !== null || landscape.status === 'loading'}
                  onClick={() => void computeLandscape()}
                >
                  損失ランドスケープを計算する
                </button>
              </div>
              {optionsError === null ? (
                <p className={landscapeStyles.lead}>
                  {landscapePointCount(options)} 点で forward と backward
                  を回します。数十秒〜数分かかります。
                </p>
              ) : (
                <p role="alert" className={landscapeStyles.error}>
                  {optionsError}
                </p>
              )}
              {landscape.status === 'loading' ? (
                <p role="status">損失ランドスケープを計算しています…</p>
              ) : null}
              {landscape.status === 'error' ? (
                <p role="alert" className={landscapeStyles.error}>
                  {landscape.message}
                </p>
              ) : null}
              {landscape.status === 'ready' ? (
                <LandscapeView landscape={landscape.value} fileBase={fileBase} />
              ) : null}
            </section>
          </>
        )}
      </main>
    </div>
  )
}
