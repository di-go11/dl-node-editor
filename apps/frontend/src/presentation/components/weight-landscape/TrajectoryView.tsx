import { useMemo } from 'react'

import type { WeightTrajectory } from '../../../entity/trained-model/weight-analysis'
import { formatRatio, trajectoryToCsv } from '../../../entity/trained-model/weight-analysis'
import { downloadText } from '../history/export-files'

import { PlotlyChart } from './PlotlyChart'
import { readChartTheme, trajectoryFigure } from './plot-figures'
import styles from './WeightLandscape.module.css'

/** (B) 最適化軌跡: 寄与率、3 次元の図、点の表、CSV */
export function TrajectoryView({
  trajectory,
  fileBase,
}: {
  readonly trajectory: WeightTrajectory
  /** CSV のファイル名の先頭 */
  readonly fileBase: string
}) {
  const figure = useMemo(() => trajectoryFigure(trajectory, readChartTheme()), [trajectory])
  const ratios = trajectory.explainedVarianceRatio
  const covered = ratios.reduce((sum, r) => sum + r, 0)

  return (
    <>
      <ul className={styles.tiles} aria-label="最適化軌跡の要約">
        <li className={styles.tile}>
          <span className={styles.tileLabel}>パラメータの要素数</span>
          <span className={styles.tileValue}>{trajectory.parameterCount.toLocaleString()}</span>
        </li>
        {ratios.map((ratio, index) => (
          <li key={index} className={styles.tile}>
            <span className={styles.tileLabel}>PC{index + 1} の寄与率</span>
            <span className={styles.tileValue}>{formatRatio(ratio)}</span>
          </li>
        ))}
        <li className={styles.tile}>
          <span className={styles.tileLabel}>3 軸で表せている割合</span>
          <span className={styles.tileValue}>{formatRatio(covered)}</span>
        </li>
      </ul>
      {trajectory.points.length < 2 ? (
        <p className={styles.muted}>スナップショットが 1 つだけなので、軌跡は描けません。</p>
      ) : (
        <PlotlyChart
          data={figure.data}
          layout={figure.layout}
          label="最適化軌跡(主成分 1〜3 の 3 次元)"
        />
      )}
      <div className={styles.actions}>
        <button
          type="button"
          onClick={() =>
            downloadText(`${fileBase}_trajectory.csv`, 'text/csv', trajectoryToCsv(trajectory))
          }
        >
          最適化軌跡を CSV で保存
        </button>
      </div>
      <details>
        <summary>点の値の表</summary>
        <table className={styles.table}>
          <thead>
            <tr>
              <th scope="col">epoch</th>
              <th scope="col">PC1</th>
              <th scope="col">PC2</th>
              <th scope="col">PC3</th>
            </tr>
          </thead>
          <tbody>
            {trajectory.points.map((p) => (
              <tr key={p.epoch}>
                <td>{p.epoch}</td>
                <td>{p.x.toPrecision(4)}</td>
                <td>{p.y.toPrecision(4)}</td>
                <td>{p.z.toPrecision(4)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </>
  )
}
