/**
 * 最適化軌跡 (B) と損失ランドスケープ (A)(docs/issues/2026-12-22/最適化軌跡と損失ランドスケープ.md)。
 * どちらも学習中に保存した重みのスナップショットから、学習エンジンが計算する。
 */

/** 中心のスナップショットからのずれを、主成分の方向に射影した座標 */
export type TrajectoryPoint = {
  readonly epoch: number
  readonly x: number
  readonly y: number
  readonly z: number
}

export type WeightTrajectory = {
  /** null ならモデル全体 */
  readonly nodeId: string | null
  readonly centerEpoch: number
  /** 対象のパラメータの要素数 */
  readonly parameterCount: number
  /** エポックの順。中心は原点 */
  readonly points: readonly TrajectoryPoint[]
  /** 主成分 1・2・3 の寄与率(最大 3 個) */
  readonly explainedVarianceRatio: readonly number[]
}

/** pca: 軌跡の主成分 1・2、random: スナップショットが足りないときの乱数の方向 */
export type LandscapeDirectionKind = 'pca' | 'random'

export type LossLandscape = {
  readonly nodeId: string | null
  readonly centerEpoch: number
  readonly parameterCount: number
  readonly directionKind: LandscapeDirectionKind
  readonly xs: readonly number[]
  readonly ys: readonly number[]
  /** 行 = ys、列 = xs */
  readonly losses: readonly (readonly number[])[]
  /** −∇L・d1、−∇L・d2(下り坂の向き)。並びは losses と同じ */
  readonly gradX: readonly (readonly number[])[]
  readonly gradY: readonly (readonly number[])[]
  /** 面に射影した軌跡(pca のときだけ) */
  readonly trajectory: readonly TrajectoryPoint[]
  readonly explainedVarianceRatio: readonly number[]
}

/** 解析の対象。nodeId が null ならモデル全体、centerEpoch が null なら最後のスナップショット */
export type AnalysisTarget = {
  readonly nodeId: string | null
  readonly centerEpoch: number | null
}

export type LossLandscapeOptions = {
  /** 一辺の点の数(3〜41 の奇数) */
  readonly gridSize: number
  /** 検証データの先頭から使うバッチの数(1〜32) */
  readonly batchCount: number
  /** 軌跡の広がりの何倍まで描くか(0 より大きく 10 以下) */
  readonly rangeScale: number
}

export const DEFAULT_LANDSCAPE_OPTIONS: LossLandscapeOptions = {
  gridSize: 15,
  batchCount: 4,
  rangeScale: 1.25,
}

export const LANDSCAPE_LIMITS = {
  gridSize: { min: 3, max: 41 },
  batchCount: { min: 1, max: 32 },
  rangeScale: { min: 0.1, max: 10 },
} as const

/** 範囲の外・偶数の格子なら、その理由(画面に出す)。正しければ null */
export function landscapeOptionsError(options: LossLandscapeOptions): string | null {
  const { gridSize, batchCount, rangeScale } = options
  if (
    !Number.isInteger(gridSize) ||
    gridSize < LANDSCAPE_LIMITS.gridSize.min ||
    gridSize > LANDSCAPE_LIMITS.gridSize.max ||
    gridSize % 2 === 0
  ) {
    return '格子の点の数は 3〜41 の奇数にしてください。'
  }
  if (
    !Number.isInteger(batchCount) ||
    batchCount < LANDSCAPE_LIMITS.batchCount.min ||
    batchCount > LANDSCAPE_LIMITS.batchCount.max
  ) {
    return 'バッチの数は 1〜32 にしてください。'
  }
  if (!(rangeScale > 0 && rangeScale <= LANDSCAPE_LIMITS.rangeScale.max)) {
    return '範囲の倍率は 0 より大きく 10 以下にしてください。'
  }
  return null
}

/** 格子の点の数(進み具合の目安に使う) */
export function landscapePointCount(options: LossLandscapeOptions): number {
  return options.gridSize * options.gridSize
}

/** 地形の要約。中心の loss と、格子の中でいちばん低い・高いところ */
export type LandscapeSummary = {
  readonly centerLoss: number
  readonly minLoss: number
  readonly minAt: { readonly x: number; readonly y: number }
  readonly maxLoss: number
  /** 中心での −∇L の面の上の大きさ */
  readonly centerSlope: number
  /**
   * 格子の端(中心から最も遠い輪)の loss の中央値が、中心の何倍か。
   * 1 に近いほど平ら(このノードの重みを動かしても loss がほとんど変わらない)
   */
  readonly edgeRise: number
}

export function landscapeSummary(landscape: LossLandscape): LandscapeSummary | null {
  const rows = landscape.losses.length
  const cols = landscape.xs.length
  if (rows === 0 || cols === 0) return null
  const cy = Math.floor(rows / 2)
  const cx = Math.floor(cols / 2)
  const centerLoss = landscape.losses[cy]?.[cx] ?? Number.NaN
  let minLoss = Number.POSITIVE_INFINITY
  let maxLoss = Number.NEGATIVE_INFINITY
  let minAt = { x: 0, y: 0 }
  const edge: number[] = []
  landscape.losses.forEach((row, iy) => {
    row.forEach((loss, ix) => {
      if (!Number.isFinite(loss)) return
      if (loss < minLoss) {
        minLoss = loss
        minAt = { x: landscape.xs[ix] ?? 0, y: landscape.ys[iy] ?? 0 }
      }
      maxLoss = Math.max(maxLoss, loss)
      if (iy === 0 || iy === rows - 1 || ix === 0 || ix === cols - 1) edge.push(loss)
    })
  })
  const gx = landscape.gradX[cy]?.[cx] ?? 0
  const gy = landscape.gradY[cy]?.[cx] ?? 0
  edge.sort((a, b) => a - b)
  const edgeMedian = edge.length === 0 ? Number.NaN : (edge[Math.floor(edge.length / 2)] ?? 0)
  return {
    centerLoss,
    minLoss,
    minAt,
    maxLoss,
    centerSlope: Math.hypot(gx, gy),
    edgeRise: centerLoss > 0 ? edgeMedian / centerLoss : Number.NaN,
  }
}

/** 格子の中心(添字と座標)。格子の点の数は奇数なので、中心は中心のスナップショットの点 */
export function landscapeCenter(
  landscape: LossLandscape,
): { readonly ix: number; readonly iy: number; readonly x: number; readonly y: number } | null {
  if (landscape.xs.length === 0 || landscape.ys.length === 0) return null
  const ix = Math.floor(landscape.xs.length / 2)
  const iy = Math.floor(landscape.ys.length / 2)
  return { ix, iy, x: landscape.xs[ix] ?? 0, y: landscape.ys[iy] ?? 0 }
}

/**
 * 中心での接平面(一次近似)の高さ。並びは losses と同じ(行 = ys、列 = xs)。
 *   log = false: L_c + ∇L・Δ = L_c − gx·Δx − gy·Δy(gx・gy は −∇L の射影)
 *   log = true : log10 L の接平面 = log10 L_c − (gx·Δx + gy·Δy) / (L_c ln 10)
 * 曲面との差が、中心から離れたときの曲がり(二次以上の項)にあたる。
 * 中心の loss が数でない(対数なら 0 以下)ときは null
 */
export function tangentPlane(
  landscape: LossLandscape,
  log: boolean,
): readonly (readonly number[])[] | null {
  const center = landscapeCenter(landscape)
  if (center === null) return null
  const loss = landscape.losses[center.iy]?.[center.ix]
  const gx = landscape.gradX[center.iy]?.[center.ix]
  const gy = landscape.gradY[center.iy]?.[center.ix]
  if (loss === undefined || gx === undefined || gy === undefined) return null
  if (!Number.isFinite(loss) || !Number.isFinite(gx) || !Number.isFinite(gy)) return null
  if (log && !(loss > 0)) return null
  const base = log ? Math.log10(loss) : loss
  const scale = log ? 1 / (loss * Math.LN10) : 1
  return landscape.ys.map((y) =>
    landscape.xs.map((x) => base - (gx * (x - center.x) + gy * (y - center.y)) * scale),
  )
}

/** 矢印 1 本(データの座標) */
export type Arrow = {
  readonly x: number
  readonly y: number
  readonly dx: number
  readonly dy: number
  /** 元の −∇L の面の上の大きさ(色・ツールチップに使う) */
  readonly magnitude: number
}

/**
 * 地形の格子の −∇L を矢印にする。maxArrows 本(一辺)を超える格子は間引く。
 * 矢印の長さは向きが読めるように、いちばん長いものが格子の間隔の 0.9 倍になるようにそろえる
 * (大きさは色と magnitude で見せる)。x と y の目盛りが違うので、それぞれの間隔で割ってから比べる
 */
export function landscapeArrows(landscape: LossLandscape, maxPerSide = 15): readonly Arrow[] {
  const { xs, ys } = landscape
  if (xs.length < 2 || ys.length < 2) return []
  const stride = Math.max(1, Math.ceil(xs.length / maxPerSide))
  const stepX = Math.abs((xs[1] ?? 0) - (xs[0] ?? 0)) * stride
  const stepY = Math.abs((ys[1] ?? 0) - (ys[0] ?? 0)) * stride
  if (!(stepX > 0 && stepY > 0)) return []
  const picked: { x: number; y: number; gx: number; gy: number }[] = []
  for (let iy = 0; iy < ys.length; iy += stride) {
    for (let ix = 0; ix < xs.length; ix += stride) {
      const gx = landscape.gradX[iy]?.[ix]
      const gy = landscape.gradY[iy]?.[ix]
      if (gx === undefined || gy === undefined || !Number.isFinite(gx) || !Number.isFinite(gy)) {
        continue
      }
      picked.push({ x: xs[ix] ?? 0, y: ys[iy] ?? 0, gx, gy })
    }
  }
  const longest = Math.max(0, ...picked.map((p) => Math.hypot(p.gx / stepX, p.gy / stepY)))
  if (longest === 0) return []
  const scale = 0.9 / longest
  return picked.map((p) => ({
    x: p.x,
    y: p.y,
    dx: p.gx * scale,
    dy: p.gy * scale,
    magnitude: Math.hypot(p.gx, p.gy),
  }))
}

function csvNumber(value: number): string {
  return Number.isFinite(value) ? String(value) : ''
}

function csvText(value: string): string {
  return /[",\n]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value
}

/** 軌跡の CSV(1 行 = エポック) */
export function trajectoryToCsv(trajectory: WeightTrajectory): string {
  const node = csvText(trajectory.nodeId ?? '(model)')
  const lines = ['node_id,center_epoch,epoch,pc1,pc2,pc3']
  for (const p of trajectory.points) {
    lines.push(
      [node, trajectory.centerEpoch, p.epoch, csvNumber(p.x), csvNumber(p.y), csvNumber(p.z)].join(
        ',',
      ),
    )
  }
  return `${lines.join('\n')}\n`
}

/** 地形の CSV(1 行 = 格子の点) */
export function landscapeToCsv(landscape: LossLandscape): string {
  const node = csvText(landscape.nodeId ?? '(model)')
  const lines = ['node_id,center_epoch,direction_kind,x,y,loss,neg_grad_x,neg_grad_y']
  landscape.ys.forEach((y, iy) => {
    landscape.xs.forEach((x, ix) => {
      lines.push(
        [
          node,
          landscape.centerEpoch,
          landscape.directionKind,
          csvNumber(x),
          csvNumber(y),
          csvNumber(landscape.losses[iy]?.[ix] ?? Number.NaN),
          csvNumber(landscape.gradX[iy]?.[ix] ?? Number.NaN),
          csvNumber(landscape.gradY[iy]?.[ix] ?? Number.NaN),
        ].join(','),
      )
    })
  })
  return `${lines.join('\n')}\n`
}

/** 寄与率の表示(例: `88.4%`) */
export function formatRatio(ratio: number | undefined): string {
  return ratio === undefined || !Number.isFinite(ratio) ? '—' : `${(ratio * 100).toFixed(1)}%`
}
