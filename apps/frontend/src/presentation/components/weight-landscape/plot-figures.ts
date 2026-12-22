import type { Data, Layout } from 'plotly.js-dist-min'

import type { LossLandscape, WeightTrajectory } from '../../../entity/trained-model/weight-analysis'
import {
  formatRatio,
  landscapeArrows,
  landscapeCenter,
  tangentPlane,
} from '../../../entity/trained-model/weight-analysis'

/**
 * plotly に渡すグラフの中身(data と layout)を作る。描画とは分けて、テストで中身を確かめられるようにする。
 * 色はテーマの CSS 変数から読んだ値を受け取る(plotly は CSS 変数を解釈しないため)
 */

export type ChartTheme = {
  readonly text: string
  readonly muted: string
  readonly border: string
  readonly surface: string
  /** 軌跡の線と点(カテゴリの 1 番目) */
  readonly series1: string
  /** 地形の上に重ねる軌跡(1 番目と区別できる 2 番目) */
  readonly series2: string
  /** 矢印 */
  readonly arrow: string
}

/** loss の大きさの色(1 色の明るい→暗い。低い loss ほど明るい) */
const LOSS_COLORSCALE: [number, string][] = [
  [0, '#eff6ff'],
  [0.25, '#bfdbfe'],
  [0.5, '#60a5fa'],
  [0.75, '#2563eb'],
  [1, '#1e3a8a'],
]

/** エポックの色(1 色の明るい→暗い。後のエポックほど暗い) */
const EPOCH_COLORSCALE: [number, string][] = [
  [0, '#fde7d6'],
  [0.5, '#f47230'],
  [1, '#7c2d12'],
]

export function readChartTheme(element: Element = document.documentElement): ChartTheme {
  const style = getComputedStyle(element)
  const read = (name: string, fallback: string) => style.getPropertyValue(name).trim() || fallback
  return {
    text: read('--color-text', '#1e293b'),
    muted: read('--color-text-muted', '#64748b'),
    border: read('--color-border', '#d6dde6'),
    surface: read('--color-surface', '#ffffff'),
    series1: read('--chart-series-1', '#257de0'),
    series2: read('--chart-series-2', '#f47230'),
    arrow: read('--color-text', '#1e293b'),
  }
}

function baseLayout(theme: ChartTheme): Partial<Layout> {
  return {
    paper_bgcolor: theme.surface,
    plot_bgcolor: theme.surface,
    font: { color: theme.text, size: 12 },
    margin: { l: 56, r: 16, t: 16, b: 48 },
    showlegend: true,
    legend: { orientation: 'h', y: -0.15 },
  }
}

function axis(theme: ChartTheme, title: string) {
  return {
    title: { text: title },
    gridcolor: theme.border,
    zerolinecolor: theme.muted,
    color: theme.text,
  }
}

/** 主成分の軸の名前(寄与率つき) */
export function pcAxisTitle(index: number, ratios: readonly number[]): string {
  return `PC${index + 1} (${formatRatio(ratios[index])})`
}

/**
 * (B) 最適化軌跡の 3 次元の図。点の色はエポック、向きは次のスナップショットへの移動(コーン)。
 * 中心(座標の原点)のスナップショットには印を付ける
 */
export function trajectoryFigure(
  trajectory: WeightTrajectory,
  theme: ChartTheme,
): { data: Data[]; layout: Partial<Layout> } {
  const points = trajectory.points
  const ratios = trajectory.explainedVarianceRatio
  const hover = points.map(
    (p) =>
      `epoch ${p.epoch}<br>PC1 ${p.x.toPrecision(4)}<br>PC2 ${p.y.toPrecision(4)}<br>PC3 ${p.z.toPrecision(4)}`,
  )
  const data: Data[] = [
    {
      type: 'scatter3d',
      mode: 'lines+markers+text',
      name: 'スナップショット',
      x: points.map((p) => p.x),
      y: points.map((p) => p.y),
      z: points.map((p) => p.z),
      text: points.map((p) => String(p.epoch)),
      textposition: 'top center',
      textfont: { color: theme.muted, size: 11 },
      hovertext: hover,
      hoverinfo: 'text',
      line: { color: theme.series1, width: 4 },
      marker: {
        size: 6,
        color: points.map((p) => p.epoch),
        colorscale: EPOCH_COLORSCALE,
        line: { color: theme.surface, width: 2 },
        colorbar: { title: { text: 'epoch' }, thickness: 12, len: 0.6 },
      },
    },
  ]
  // 移動の向き: 各区間の中点に、次の点への向きのコーンを置く
  if (points.length >= 2) {
    const segments = points.slice(0, -1).map((p, i) => {
      const q = points[i + 1] ?? p
      return { p, q }
    })
    data.push({
      type: 'cone',
      name: '移動の向き',
      x: segments.map(({ p, q }) => (p.x + q.x) / 2),
      y: segments.map(({ p, q }) => (p.y + q.y) / 2),
      z: segments.map(({ p, q }) => (p.z + q.z) / 2),
      u: segments.map(({ p, q }) => q.x - p.x),
      v: segments.map(({ p, q }) => q.y - p.y),
      w: segments.map(({ p, q }) => q.z - p.z),
      sizemode: 'scaled',
      sizeref: 0.4,
      anchor: 'center',
      colorscale: [
        [0, theme.series1],
        [1, theme.series1],
      ],
      showscale: false,
      hoverinfo: 'skip',
      showlegend: true,
    })
  }
  const center = points.find((p) => p.epoch === trajectory.centerEpoch)
  if (center !== undefined) {
    data.push({
      type: 'scatter3d',
      mode: 'markers',
      name: `中心 (epoch ${trajectory.centerEpoch})`,
      x: [center.x],
      y: [center.y],
      z: [center.z],
      marker: {
        size: 10,
        color: theme.series1,
        symbol: 'diamond',
        line: { color: theme.surface, width: 2 },
      },
      hoverinfo: 'skip',
    })
  }
  return {
    data,
    layout: {
      ...baseLayout(theme),
      margin: { l: 0, r: 0, t: 0, b: 0 },
      scene: {
        xaxis: axis(theme, pcAxisTitle(0, ratios)),
        yaxis: axis(theme, pcAxisTitle(1, ratios)),
        zaxis: axis(theme, pcAxisTitle(2, ratios)),
        aspectmode: 'cube',
      },
    },
  }
}

/** loss の表示の値(対数なら log10。0 以下は表示できないので null) */
function lossValue(loss: number, log: boolean): number | null {
  if (!Number.isFinite(loss)) return null
  if (!log) return loss
  return loss > 0 ? Math.log10(loss) : null
}

function directionTitle(landscape: LossLandscape, index: number): string {
  return landscape.directionKind === 'pca'
    ? pcAxisTitle(index, landscape.explainedVarianceRatio)
    : `乱数の方向 ${index + 1}`
}

/**
 * (A) 損失ランドスケープの 2 次元の図: 等高線(loss の色)の上に、−∇L の矢印(下り坂の向き)と、
 * 面に射影した学習の軌跡を重ねる。矢印は annotation で描き、根元に見えない点を置いてツールチップを出す
 */
export function landscapeContourFigure(
  landscape: LossLandscape,
  theme: ChartTheme,
  log: boolean,
): { data: Data[]; layout: Partial<Layout> } {
  const z = landscape.losses.map((row) => row.map((loss) => lossValue(loss, log)))
  const lossLabel = log ? 'log10(loss)' : 'loss'
  const arrows = landscapeArrows(landscape)
  const data: Data[] = [
    {
      type: 'contour',
      name: lossLabel,
      x: [...landscape.xs],
      y: [...landscape.ys],
      z,
      colorscale: LOSS_COLORSCALE,
      contours: {
        coloring: 'heatmap',
        showlabels: true,
        labelfont: { color: theme.text, size: 10 },
      },
      line: { color: theme.surface, width: 1 },
      colorbar: { title: { text: lossLabel }, thickness: 12 },
      hovertemplate: `x %{x:.3g}<br>y %{y:.3g}<br>${lossLabel} %{z:.4g}<extra></extra>`,
      showlegend: false,
    },
    {
      type: 'scatter',
      mode: 'markers',
      name: '−∇L(下り坂の向き)',
      x: arrows.map((a) => a.x),
      y: arrows.map((a) => a.y),
      // 当たり判定のための見えない点(矢印の根元)
      marker: { size: 12, color: 'rgba(0,0,0,0)' },
      hovertext: arrows.map((a) => `|−∇L| = ${a.magnitude.toPrecision(3)}`),
      hoverinfo: 'text',
      showlegend: false,
    },
  ]
  if (landscape.trajectory.length > 0) {
    data.push({
      type: 'scatter',
      mode: 'lines+markers+text',
      name: '学習の軌跡(面に射影)',
      x: landscape.trajectory.map((p) => p.x),
      y: landscape.trajectory.map((p) => p.y),
      text: landscape.trajectory.map((p) => String(p.epoch)),
      textposition: 'top right',
      textfont: { color: theme.text, size: 11 },
      line: { color: theme.series2, width: 2 },
      marker: { size: 8, color: theme.series2, line: { color: theme.surface, width: 2 } },
      hovertext: landscape.trajectory.map((p) => `epoch ${p.epoch}`),
      hoverinfo: 'text',
    })
  }
  return {
    data,
    layout: {
      ...baseLayout(theme),
      xaxis: { ...axis(theme, directionTitle(landscape, 0)), range: rangeOf(landscape.xs) },
      yaxis: { ...axis(theme, directionTitle(landscape, 1)), range: rangeOf(landscape.ys) },
      annotations: arrows.map((a) => ({
        x: a.x + a.dx,
        y: a.y + a.dy,
        ax: a.x,
        ay: a.y,
        xref: 'x' as const,
        yref: 'y' as const,
        axref: 'x' as const,
        ayref: 'y' as const,
        text: '',
        showarrow: true,
        arrowhead: 2,
        arrowsize: 1,
        arrowwidth: 1.5,
        arrowcolor: theme.arrow,
      })),
    },
  }
}

function rangeOf(values: readonly number[]): [number, number] | undefined {
  if (values.length === 0) return undefined
  return [Math.min(...values), Math.max(...values)]
}

/**
 * 接平面の高さのうち、曲面の高さの範囲(上下に 10% の余裕)から外れるところを null にする。
 * 平面は格子の端で曲面よりずっと上や下に行くことがあり、そのまま描くと高さの軸が広がって曲面がつぶれるため
 */
function clipToSurface(
  plane: readonly (readonly number[])[],
  surface: readonly (readonly (number | null)[])[],
): (number | null)[][] {
  const heights = surface.flat().filter((v): v is number => v !== null)
  if (heights.length === 0) return plane.map((row) => row.map(() => null))
  const low = Math.min(...heights)
  const high = Math.max(...heights)
  const margin = (high - low) * 0.1
  return plane.map((row) => row.map((v) => (v < low - margin || v > high + margin ? null : v)))
}

/**
 * (A) 損失ランドスケープの 3 次元の図: 曲面(高さ = loss)と、面に沿った下り坂の向きのコーン。
 * コーンの向きは (−∂L/∂x, −∂L/∂y, その向きに進んだときの高さの変化) で、曲面に接する。
 * showTangent なら中心での接平面(一次近似)を半透明で重ね、中心の点に印を付ける
 */
export function landscapeSurfaceFigure(
  landscape: LossLandscape,
  theme: ChartTheme,
  log: boolean,
  showTangent = true,
): { data: Data[]; layout: Partial<Layout> } {
  const z = landscape.losses.map((row) => row.map((loss) => lossValue(loss, log)))
  const lossLabel = log ? 'log10(loss)' : 'loss'
  const arrows = landscapeArrows(landscape, 9)
  const cones = arrows.flatMap((a) => {
    const ix = landscape.xs.indexOf(a.x)
    const iy = landscape.ys.indexOf(a.y)
    const loss = landscape.losses[iy]?.[ix]
    const height = loss === undefined ? null : lossValue(loss, log)
    if (height === null || loss === undefined) return []
    // 曲面の傾き: d(高さ)/d(移動) = ∇h・(dx, dy)、∇L = −(gx, gy)。対数なら ∇log10 L = ∇L / (L ln 10)
    const gx = landscape.gradX[iy]?.[ix] ?? 0
    const gy = landscape.gradY[iy]?.[ix] ?? 0
    const drop = -(gx * a.dx + gy * a.dy) / (log ? loss * Math.LN10 : 1)
    return [{ x: a.x, y: a.y, z: height, u: a.dx, v: a.dy, w: drop }]
  })
  const data: Data[] = [
    {
      type: 'surface',
      name: lossLabel,
      x: [...landscape.xs],
      y: [...landscape.ys],
      z,
      colorscale: LOSS_COLORSCALE,
      colorbar: { title: { text: lossLabel }, thickness: 12, len: 0.6 },
      hovertemplate: `x %{x:.3g}<br>y %{y:.3g}<br>${lossLabel} %{z:.4g}<extra></extra>`,
      opacity: 0.95,
    },
  ]
  const plane = showTangent ? tangentPlane(landscape, log) : null
  const center = landscapeCenter(landscape)
  if (plane !== null && center !== null) {
    data.push({
      type: 'surface',
      name: '接平面(中心での一次近似)',
      x: [...landscape.xs],
      y: [...landscape.ys],
      z: clipToSurface(plane, z),
      colorscale: [
        [0, theme.muted],
        [1, theme.muted],
      ],
      showscale: false,
      opacity: 0.45,
      showlegend: true,
      hovertemplate: `接平面<br>x %{x:.3g}<br>y %{y:.3g}<br>${lossLabel} %{z:.4g}<extra></extra>`,
    })
    data.push({
      type: 'scatter3d',
      mode: 'markers',
      name: `中心 (epoch ${landscape.centerEpoch})`,
      x: [center.x],
      y: [center.y],
      z: [plane[center.iy]?.[center.ix] ?? null],
      marker: { size: 6, color: theme.text, line: { color: theme.surface, width: 2 } },
      hoverinfo: 'skip',
    })
  }
  if (cones.length > 0) {
    data.push({
      type: 'cone',
      name: '下り坂の向き',
      x: cones.map((c) => c.x),
      y: cones.map((c) => c.y),
      z: cones.map((c) => c.z),
      u: cones.map((c) => c.u),
      v: cones.map((c) => c.v),
      w: cones.map((c) => c.w),
      sizemode: 'scaled',
      sizeref: 0.5,
      anchor: 'tail',
      colorscale: [
        [0, theme.series2],
        [1, theme.series2],
      ],
      showscale: false,
      hoverinfo: 'skip',
      showlegend: true,
    })
  }
  return {
    data,
    layout: {
      ...baseLayout(theme),
      margin: { l: 0, r: 0, t: 0, b: 0 },
      scene: {
        xaxis: axis(theme, directionTitle(landscape, 0)),
        yaxis: axis(theme, directionTitle(landscape, 1)),
        zaxis: axis(theme, lossLabel),
        aspectmode: 'cube',
      },
    },
  }
}
