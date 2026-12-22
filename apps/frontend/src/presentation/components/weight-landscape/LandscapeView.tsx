import { useMemo, useState } from 'react'

import type { LossLandscape } from '../../../entity/trained-model/weight-analysis'
import { landscapeSummary, landscapeToCsv } from '../../../entity/trained-model/weight-analysis'
import { downloadText } from '../history/export-files'

import { PlotlyChart } from './PlotlyChart'
import { landscapeContourFigure, landscapeSurfaceFigure, readChartTheme } from './plot-figures'
import styles from './WeightLandscape.module.css'

type View = 'contour' | 'surface'

function formatLoss(value: number): string {
  return Number.isFinite(value) ? value.toPrecision(4) : '—'
}

/** (A) 損失ランドスケープ: 要約、等高線と矢印 / 3 次元の曲面、CSV */
export function LandscapeView({
  landscape,
  fileBase,
}: {
  readonly landscape: LossLandscape
  readonly fileBase: string
}) {
  const [view, setView] = useState<View>('contour')
  const [log, setLog] = useState(true)
  const [showTangent, setShowTangent] = useState(true)
  const figure = useMemo(() => {
    const theme = readChartTheme()
    return view === 'contour'
      ? landscapeContourFigure(landscape, theme, log)
      : landscapeSurfaceFigure(landscape, theme, log, showTangent)
  }, [landscape, view, log, showTangent])
  const summary = landscapeSummary(landscape)

  return (
    <>
      {landscape.directionKind === 'random' ? (
        <p className={styles.lead}>
          スナップショットが足りないため、軌跡の主成分ではなく、乱数の方向(フィルタごとに大きさをそろえたもの)で描いています。学習の軌跡は重ねません。
        </p>
      ) : null}
      {summary === null ? null : (
        <ul className={styles.tiles} aria-label="損失ランドスケープの要約">
          <li className={styles.tile}>
            <span className={styles.tileLabel}>中心の loss(epoch {landscape.centerEpoch})</span>
            <span className={styles.tileValue}>{formatLoss(summary.centerLoss)}</span>
          </li>
          <li className={styles.tile}>
            <span className={styles.tileLabel}>格子の中の最小の loss</span>
            <span className={styles.tileValue}>{formatLoss(summary.minLoss)}</span>
          </li>
          <li className={styles.tile}>
            <span className={styles.tileLabel}>端の loss ÷ 中心の loss</span>
            <span className={styles.tileValue}>
              {Number.isFinite(summary.edgeRise) ? `${summary.edgeRise.toFixed(2)} 倍` : '—'}
            </span>
          </li>
          <li className={styles.tile}>
            <span className={styles.tileLabel}>中心の傾き |−∇L|</span>
            <span className={styles.tileValue}>{summary.centerSlope.toPrecision(3)}</span>
          </li>
        </ul>
      )}
      <div className={styles.actions}>
        <span role="group" aria-label="図の種類">
          <button
            type="button"
            aria-pressed={view === 'contour'}
            onClick={() => setView('contour')}
          >
            等高線と矢印
          </button>
          <button
            type="button"
            aria-pressed={view === 'surface'}
            onClick={() => setView('surface')}
          >
            3 次元の曲面
          </button>
        </span>
        <label>
          <input type="checkbox" checked={log} onChange={(e) => setLog(e.target.checked)} /> loss
          を対数で表示
        </label>
        {view === 'surface' ? (
          <label>
            <input
              type="checkbox"
              checked={showTangent}
              onChange={(e) => setShowTangent(e.target.checked)}
            />{' '}
            中心の接平面を重ねる
          </label>
        ) : null}
        <button
          type="button"
          onClick={() =>
            downloadText(`${fileBase}_loss_landscape.csv`, 'text/csv', landscapeToCsv(landscape))
          }
        >
          損失ランドスケープを CSV で保存
        </button>
      </div>
      {view === 'surface' && showTangent ? (
        <p className={styles.lead}>
          灰色の平面は、中心での loss の一次近似(L +
          ∇L・Δ)です。曲面が平面から離れるほど、中心から離れたときに勾配だけでは
          説明できない曲がり(二次以上の項)が大きいことを表します。中心が谷底なら、平面はほぼ水平になります。
        </p>
      ) : null}
      <PlotlyChart
        data={figure.data}
        layout={figure.layout}
        label={
          view === 'contour'
            ? '損失ランドスケープ(等高線と負の勾配)'
            : '損失ランドスケープ(3 次元の曲面)'
        }
        height={540}
      />
    </>
  )
}
