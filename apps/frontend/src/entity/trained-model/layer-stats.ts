import type { ModelGraph } from '../model-graph/model-graph'

/**
 * 層(ノード)ごとの学習の状態と、重みのスナップショット。
 * docs/issues/2026-12-16/層ごとの勾配ノルムと重みのノルムの記録.md の (A)〜(D)。
 *
 * どれもエポックの順で、再開でやり直したエポックはサーバーが後の run の値だけを返す(学習の記録のグラフと同じ扱い)。
 * 値がないもの(勾配が届かない・初期の重みが分からない・NaN / Inf)は null。0 とは区別する。
 */

/** (A) 1 ノードの値 */
export type LayerEpochStats = {
  readonly nodeId: string
  /** バッチごとの ‖∇θ_n‖₂ のエポック内の平均 */
  readonly gradNormMean: number | null
  readonly gradNormMax: number | null
  /** エポックの終わりの ‖θ_n‖₂ */
  readonly weightNorm: number | null
  /** 最後のバッチの ‖Δθ_n‖₂ / ‖θ_n‖₂ */
  readonly updateRatio: number | null
  /** 勾配に NaN / Inf があったバッチの数 */
  readonly nonfiniteBatches: number
  readonly distanceFromInit: number | null
  readonly cosineToInit: number | null
  readonly distanceFromPrevious: number | null
}

export type EpochValues<T> = {
  readonly epoch: number
  readonly values: readonly T[]
}

/** (B) パラメータ・buffer 1 つの要約 */
export type ParameterEpochStats = {
  readonly nodeId: string
  /** weight / bias / running_mean / running_var など */
  readonly name: string
  readonly isBuffer: boolean
  readonly shape: readonly number[]
  readonly numel: number
  readonly l2Norm: number | null
  readonly mean: number | null
  readonly std: number | null
  readonly min: number | null
  readonly max: number | null
  /** |x| < 1e-3 の割合 */
  readonly nearZeroRatio: number | null
  /** [min, max] を等分した区間ごとの個数 */
  readonly histogram: readonly number[]
}

/** (C) パラメータ・buffer 1 つの、チャネルごとのベクトル */
export type ChannelVector = {
  readonly nodeId: string
  readonly name: string
  readonly isBuffer: boolean
  /** values: 値そのもの(bias、BN の γ・β など)。out_norm: 出力チャネルごとの L2 ノルム(Conv / Linear の weight) */
  readonly reduction: 'values' | 'out_norm'
  readonly values: readonly (number | null)[]
}

/** (D) 保存したスナップショット 1 つ */
export type WeightSnapshot = {
  /** 終了したエポック数。学習開始前の初期の重みは 0 */
  readonly epoch: number
  readonly isInit: boolean
  readonly isFixed: boolean
  readonly isBest: boolean
  readonly precision: 'fp32' | 'fp16'
  readonly bytes: number
}

export type WeightSnapshotList = {
  readonly snapshots: readonly WeightSnapshot[]
  readonly totalBytes: number
}

/** モデルグラフのうち、表示名と Conv → BN の組に使うところだけ */
export type GraphNodeOutline = {
  readonly id: string
  /** 層の種類(conv2d / batch_norm など。契約の NodeSpec の type) */
  readonly type: string
  /** 入力元のノード(グラフ入力は含めない) */
  readonly inputIds: readonly string[]
}

/**
 * エディタのモデルグラフから概要を作る(進捗画面で、学習に送ったグラフを使うため)。
 * ノードの ID と層の種類は、学習に送る JSON(toProtoJson)と同じ
 */
export function outlineOfGraph(graph: ModelGraph): readonly GraphNodeOutline[] {
  return graph.nodes.map((node) => ({
    id: node.id,
    type: node.spec.kind,
    inputIds: node.inputs.flatMap((input) =>
      input.source.kind === 'node-output' ? [input.source.nodeId] : [],
    ),
  }))
}

// ------------------------------------------------------------
// (A) 層ごとの状態
// ------------------------------------------------------------

/** ヒートマップ・折れ線で選べる値。scale が log なら色・縦軸を log10 にする */
export const LAYER_STAT_METRICS = {
  gradNormMean: {
    label: '勾配ノルム(平均)',
    scale: 'log',
    help: '入力側の層ほど何桁も小さければ勾配消失。',
  },
  weightNorm: {
    label: '重みのノルム',
    scale: 'log',
    help: '大きくなり続けていないか・0 に向かっていないか。',
  },
  updateRatio: {
    label: '更新率(最後のバッチ)',
    scale: 'log',
    help: '目安は 1e-3 前後。1e-5 以下なら事実上止まっている。',
  },
  distanceFromInit: {
    label: '初期値からの距離',
    scale: 'log',
    help: '学習全体でその層がどれだけ動いたか(初期値のノルムとの比)。',
  },
  distanceFromPrevious: {
    label: '前のエポックからの距離',
    scale: 'log',
    help: 'このエポックでどれだけ動いたか(前のエポックのノルムとの比)。',
  },
  cosineToInit: {
    label: '初期値とのコサイン類似度',
    scale: 'linear',
    help: '1 に近いままなら、初期値の向きのまま伸び縮みしただけ。',
  },
} as const satisfies Record<
  keyof Omit<LayerEpochStats, 'nodeId' | 'nonfiniteBatches' | 'gradNormMax'>,
  { readonly label: string; readonly scale: 'log' | 'linear'; readonly help: string }
>

export type LayerStatMetric = keyof typeof LAYER_STAT_METRICS

export function isLayerStatMetric(value: string): value is LayerStatMetric {
  return Object.hasOwn(LAYER_STAT_METRICS, value)
}

/** ノードの並び(最初に現れた順 = グラフの実行順。入力側が先) */
export function layerNodeIds(epochs: readonly EpochValues<LayerEpochStats>[]): readonly string[] {
  const seen = new Set<string>()
  for (const { values } of epochs) for (const layer of values) seen.add(layer.nodeId)
  return [...seen]
}

/** ヒートマップの値。rows[ノード][エポック]。そのエポックに行がなければ null */
export type LayerHeatmap = {
  readonly nodeIds: readonly string[]
  readonly epochs: readonly number[]
  readonly rows: readonly (readonly (number | null)[])[]
}

export function layerHeatmap(
  epochs: readonly EpochValues<LayerEpochStats>[],
  metric: LayerStatMetric,
): LayerHeatmap {
  const nodeIds = layerNodeIds(epochs)
  const byEpoch = epochs.map(
    ({ values }) => new Map(values.map((layer) => [layer.nodeId, layer[metric]])),
  )
  return {
    nodeIds,
    epochs: epochs.map((e) => e.epoch),
    rows: nodeIds.map((nodeId) => byEpoch.map((values) => values.get(nodeId) ?? null)),
  }
}

/**
 * 値を色の位置(0〜1)にする関数。scale が log なら log10 で比べる。
 * log で 0 以下の値は、最小の位置(0)にする(更新率 0 = 止まっている、を最も暗い側に寄せる)。
 * 有限の値が 1 つもなければ、すべて null
 */
export function colorPositionOf(
  values: readonly (number | null)[],
  scale: 'log' | 'linear',
): (value: number | null) => number | null {
  const transform = (v: number) => (scale === 'log' ? Math.log10(v) : v)
  const usable = values.filter(
    (v): v is number => v !== null && Number.isFinite(v) && (scale === 'linear' || v > 0),
  )
  if (usable.length === 0) return () => null
  const transformed = usable.map(transform)
  const low = Math.min(...transformed)
  const high = Math.max(...transformed)
  return (value) => {
    if (value === null || !Number.isFinite(value)) return null
    if (scale === 'log' && value <= 0) return 0
    if (high === low) return 0.5
    return Math.min(1, Math.max(0, (transform(value) - low) / (high - low)))
  }
}

/** 勾配に NaN / Inf があったノードとエポック(警告に出す) */
export type NonfiniteWarning = {
  readonly nodeId: string
  readonly epoch: number
  readonly batches: number
}

export function nonfiniteWarnings(
  epochs: readonly EpochValues<LayerEpochStats>[],
): readonly NonfiniteWarning[] {
  return epochs.flatMap(({ epoch, values }) =>
    values
      .filter((layer) => layer.nonfiniteBatches > 0)
      .map((layer) => ({ nodeId: layer.nodeId, epoch, batches: layer.nonfiniteBatches })),
  )
}

/** ノードの表示名(例: `conv2d conv_12`)。グラフが分からなければ ID だけ */
export function nodeLabel(nodeId: string, outline: readonly GraphNodeOutline[] | null): string {
  const node = outline?.find((n) => n.id === nodeId)
  return node === undefined ? nodeId : `${node.type} ${nodeId}`
}

/**
 * Conv の出力を直接受ける BatchNorm。Conv の直後に BN があると Conv の重みの大きさは出力に効かないので、
 * 「使われていないチャネル」は BN の γ で見る(issue の「解釈の注意」)。なければ null
 */
export function batchNormAfter(
  nodeId: string,
  outline: readonly GraphNodeOutline[] | null,
): string | null {
  if (outline === null) return null
  const node = outline.find((n) => n.id === nodeId)
  if (node?.type !== 'conv2d') return null
  return (
    outline.find(
      (n) => n.type === 'batch_norm' && n.inputIds.length === 1 && n.inputIds[0] === nodeId,
    )?.id ?? null
  )
}

const LAYER_CSV_COLUMNS = [
  'grad_norm_mean',
  'grad_norm_max',
  'weight_norm',
  'update_ratio',
  'nonfinite_batches',
  'distance_from_init',
  'cosine_to_init',
  'distance_from_previous',
] as const

function csvNumber(value: number | null): string {
  return value === null || !Number.isFinite(value) ? '' : String(value)
}

function csvText(value: string): string {
  return /[",\r\n]/.test(value) ? `"${value.replaceAll('"', '""')}"` : value
}

function csvLines(header: readonly string[], rows: readonly (readonly string[])[]): string {
  return [header.join(','), ...rows.map((row) => row.join(','))].join('\r\n') + '\r\n'
}

const nodeTypeOf = (nodeId: string, outline: readonly GraphNodeOutline[] | null) =>
  csvText(outline?.find((n) => n.id === nodeId)?.type ?? '')

/** `<モデル名>_layer_stats.csv` の中身。1 行 = 1 エポック × 1 ノード */
export function layerStatsToCsv(
  epochs: readonly EpochValues<LayerEpochStats>[],
  outline: readonly GraphNodeOutline[] | null,
): string {
  const header = ['epoch', 'node_id', 'node_type', ...LAYER_CSV_COLUMNS].join(',')
  const lines = epochs.flatMap(({ epoch, values }) =>
    values.map((layer) => {
      const type = outline?.find((n) => n.id === layer.nodeId)?.type ?? ''
      return [
        String(epoch),
        csvText(layer.nodeId),
        csvText(type),
        csvNumber(layer.gradNormMean),
        csvNumber(layer.gradNormMax),
        csvNumber(layer.weightNorm),
        csvNumber(layer.updateRatio),
        String(layer.nonfiniteBatches),
        csvNumber(layer.distanceFromInit),
        csvNumber(layer.cosineToInit),
        csvNumber(layer.distanceFromPrevious),
      ].join(',')
    }),
  )
  return [header, ...lines].join('\r\n') + '\r\n'
}

// ------------------------------------------------------------
// (B)(C) パラメータ
// ------------------------------------------------------------

/** パラメータの名前の並び(最初に現れた順) */
export function parameterNames(
  epochs: readonly EpochValues<{ readonly name: string }>[],
): readonly string[] {
  const seen = new Set<string>()
  for (const { values } of epochs) for (const value of values) seen.add(value.name)
  return [...seen]
}

/**
 * `<モデル名>_<ノード>_parameter_stats.csv` の中身。1 行 = 1 エポック × 1 パラメータ。
 * shape は `4x3x1x1` の形で書く。ヒストグラムは区間ごとの列(hist_0 …)に分ける(区間は [min, max] の等分)
 */
export function parameterStatsToCsv(
  epochs: readonly EpochValues<ParameterEpochStats>[],
  outline: readonly GraphNodeOutline[] | null,
): string {
  const bins = Math.max(0, ...epochs.flatMap(({ values }) => values.map((p) => p.histogram.length)))
  const header = [
    'epoch',
    'node_id',
    'node_type',
    'name',
    'is_buffer',
    'shape',
    'numel',
    'l2_norm',
    'mean',
    'std',
    'min',
    'max',
    'near_zero_ratio',
    ...Array.from({ length: bins }, (_, i) => `hist_${i}`),
  ]
  const rows = epochs.flatMap(({ epoch, values }) =>
    values.map((p) => [
      String(epoch),
      csvText(p.nodeId),
      nodeTypeOf(p.nodeId, outline),
      csvText(p.name),
      String(p.isBuffer),
      p.shape.join('x'),
      String(p.numel),
      csvNumber(p.l2Norm),
      csvNumber(p.mean),
      csvNumber(p.std),
      csvNumber(p.min),
      csvNumber(p.max),
      csvNumber(p.nearZeroRatio),
      ...Array.from({ length: bins }, (_, i) => {
        const count = p.histogram[i]
        return count === undefined ? '' : String(count)
      }),
    ]),
  )
  return csvLines(header, rows)
}

/**
 * `<モデル名>_<ノード>_channel_vectors.csv` の中身。1 行 = 1 エポック × 1 パラメータ × 1 チャネル(縦長の形。
 * チャネルの数がパラメータごとに違っても同じ列で読める)
 */
export function channelVectorsToCsv(
  epochs: readonly EpochValues<ChannelVector>[],
  outline: readonly GraphNodeOutline[] | null,
): string {
  const header = [
    'epoch',
    'node_id',
    'node_type',
    'name',
    'is_buffer',
    'reduction',
    'channel',
    'value',
  ]
  const rows = epochs.flatMap(({ epoch, values }) =>
    values.flatMap((c) =>
      c.values.map((value, channel) => [
        String(epoch),
        csvText(c.nodeId),
        nodeTypeOf(c.nodeId, outline),
        csvText(c.name),
        String(c.isBuffer),
        c.reduction,
        String(channel),
        csvNumber(value),
      ]),
    ),
  )
  return csvLines(header, rows)
}

/** 1 つのパラメータの、エポックごとの値(そのエポックに行がなければ含めない) */
export function seriesOf<T extends { readonly name: string }>(
  epochs: readonly EpochValues<T>[],
  name: string,
): readonly { readonly epoch: number; readonly value: T }[] {
  return epochs.flatMap(({ epoch, values }) => {
    const value = values.find((v) => v.name === name)
    return value === undefined ? [] : [{ epoch, value }]
  })
}

// ------------------------------------------------------------
// (D) スナップショット
// ------------------------------------------------------------

/** 保存した理由の表示(複数あれば並べる) */
export function snapshotReasons(snapshot: WeightSnapshot): string {
  const reasons = [
    snapshot.isInit ? '初期の重み' : null,
    snapshot.isFixed && !snapshot.isInit ? '固定のエポック' : null,
    snapshot.isBest ? 'best' : null,
  ].filter((r): r is string => r !== null)
  return reasons.join(' / ')
}

/** バイト数の表示(1024 単位) */
export function formatBytes(bytes: number): string {
  const units = ['B', 'KiB', 'MiB', 'GiB', 'TiB']
  let value = bytes
  let unit = 0
  while (value >= 1024 && unit < units.length - 1) {
    value /= 1024
    unit += 1
  }
  return unit === 0 ? `${value} ${units[0]}` : `${value.toFixed(1)} ${units[unit]}`
}

/** 一覧と合計の大きさ(進捗で届いた分から作る) */
export function snapshotListOf(snapshots: readonly WeightSnapshot[]): WeightSnapshotList {
  return { snapshots, totalBytes: snapshots.reduce((sum, s) => sum + s.bytes, 0) }
}

/** `<モデル名>_snapshots.csv` の中身。1 行 = 1 スナップショット(重みそのものは含まない) */
export function snapshotsToCsv(snapshots: readonly WeightSnapshot[]): string {
  const header = ['epoch', 'is_init', 'is_fixed', 'is_best', 'precision', 'bytes']
  const rows = snapshots.map((s) => [
    String(s.epoch),
    String(s.isInit),
    String(s.isFixed),
    String(s.isBest),
    s.precision,
    String(s.bytes),
  ])
  return csvLines(header, rows)
}
