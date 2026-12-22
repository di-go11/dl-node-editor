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

/** (A) 損失の地形: 要約、等高線と矢印 / 3 次元の曲面、CSV */
export function LandscapeView({
  landscape,
  fileBase,
}: {
  readonly landscape: LossLandscape
  readonly fileBase: string
}) {
  const [view, setView] = useState<View>('contour')
  const [log, setLog] = useState(true)
  const figure = useMemo(() => {
    const theme = readChartTheme()
    return view === 'contour'
      ? landscapeContourFigure(landscape, theme, log)
      : landscapeSurfaceFigure(landscape, theme, log)
  }, [landscape, view, log])
  const summary = landscapeSummary(landscape)

  return (
    <>
      {landscape.directionKind === 'random' ? (
        <p className={styles.lead}>
          スナップショットが足りないため、軌跡の主成分ではなく、乱数の方向(フィルタごとに大きさをそろえたもの)で描いています。学習の軌跡は重ねません。
        </p>
      ) : null}
      {summary === null ? null : (
        <ul className={styles.tiles} aria-label="地形の要約">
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
        <button
          type="button"
          onClick={() =>
            downloadText(`${fileBase}_loss_landscape.csv`, 'text/csv', landscapeToCsv(landscape))
          }
        >
          地形を CSV で保存
        </button>
      </div>
      <PlotlyChart
        data={figure.data}
        layout={figure.layout}
        label={view === 'contour' ? '損失の地形(等高線と下り坂の向き)' : '損失の地形(3 次元の曲面)'}
        height={540}
      />
    </>
  )
}
