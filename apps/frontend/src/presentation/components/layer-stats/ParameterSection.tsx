import { useEffect, useId, useState } from 'react'
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import type {
  ChannelVector,
  EpochValues,
  GraphNodeOutline,
  ParameterEpochStats,
} from '../../../entity/trained-model/layer-stats'
import {
  batchNormAfter,
  channelVectorsToCsv,
  colorPositionOf,
  nodeLabel,
  parameterNames,
  parameterStatsToCsv,
  seriesOf,
} from '../../../entity/trained-model/layer-stats'
import { useDependencies } from '../../app/dependencies'
import { downloadText, safeFileName } from '../history/export-files'

import { Heatmap } from './Heatmap'
import { CollapsibleSection } from '../history/CollapsibleSection'

type NodeData = {
  readonly nodeId: string
  readonly parameters: readonly EpochValues<ParameterEpochStats>[]
  readonly channels: readonly EpochValues<ChannelVector>[]
}

/** 読み終えた結果と、どのノードを選んだときのものか(選び直した直後は、前のノードの結果なので読み込み中とみなす) */
type Loaded =
  | { readonly forNode: string; readonly status: 'ready'; readonly nodes: readonly NodeData[] }
  | { readonly forNode: string; readonly status: 'error'; readonly message: string }

const muted = { color: 'var(--color-text-muted)' } as const

/**
 * 学習の記録の画面の「パラメータ」。ノードを選ぶと、そのノードのパラメータ・buffer ごとに
 *   - ノルムと「0 に近い要素の割合」の推移(折れ線。単位が違うので別のグラフ)
 *   - ヒストグラムの推移(縦: 区間・上が大きい値、横: エポック、色: その区間の割合)
 *   - チャネルごとのベクトルの推移(縦: チャネル、横: エポック)
 * を出す。Conv を選んだときは、その出力を直接受ける BN も並べる
 * (Conv の直後に BN があると Conv の重みの大きさは効かないので、使われていないチャネルは BN の γ で見る)。
 */
export function ParameterSection({
  modelId,
  nodeIds,
  outline,
  baseName,
}: {
  readonly modelId: string
  readonly nodeIds: readonly string[]
  readonly outline: readonly GraphNodeOutline[] | null
  /** CSV のファイル名の先頭(モデル名) */
  readonly baseName: string
}) {
  const { modelStatsApi } = useDependencies()
  const [nodeId, setNodeId] = useState(nodeIds[0] ?? '')
  const [loaded, setLoaded] = useState<Loaded | null>(null)
  const state = loaded?.forNode === nodeId ? loaded : null
  const selectId = useId()

  useEffect(() => {
    if (nodeId === '') return
    let cancelled = false
    const bn = batchNormAfter(nodeId, outline)
    const targets = bn === null ? [nodeId] : [nodeId, bn]
    void Promise.all(
      targets.map(async (target) => {
        const [parameters, channels] = await Promise.all([
          modelStatsApi.getParameterStats(modelId, target),
          modelStatsApi.getChannelVectors(modelId, target),
        ])
        if (!parameters.ok) return parameters
        if (!channels.ok) return channels
        return {
          ok: true as const,
          value: { nodeId: target, parameters: parameters.value, channels: channels.value },
        }
      }),
    ).then((results) => {
      if (cancelled) return
      const failed = results.find((r) => !r.ok)
      if (failed !== undefined && !failed.ok) {
        setLoaded({
          forNode: nodeId,
          status: 'error',
          message: `パラメータの記録を読み込めませんでした: ${failed.error.message}`,
        })
        return
      }
      setLoaded({
        forNode: nodeId,
        status: 'ready',
        nodes: results.flatMap((r) => (r.ok ? [r.value] : [])),
      })
    })
    return () => {
      cancelled = true
    }
  }, [modelStatsApi, modelId, nodeId, outline])

  return (
    <CollapsibleSection title="パラメータ">
      <label htmlFor={selectId}>ノード </label>
      <select id={selectId} value={nodeId} onChange={(event) => setNodeId(event.target.value)}>
        {nodeIds.map((id) => (
          <option key={id} value={id}>
            {nodeLabel(id, outline)}
          </option>
        ))}
      </select>
      {state === null && <p role="status">読み込んでいます…</p>}
      {state?.status === 'error' && <p role="alert">{state.message}</p>}
      {state?.status === 'ready' && (
        <p>
          {/* 表示している全ノード(Conv と、その直後の BN)の、全エポックの値 */}
          <button
            type="button"
            onClick={() =>
              downloadText(
                `${baseName}_${safeFileName(nodeId)}_parameter_stats.csv`,
                'text/csv',
                parameterStatsToCsv(mergeEpochs(state.nodes.map((n) => n.parameters)), outline),
              )
            }
          >
            パラメータの要約を CSV で保存
          </button>{' '}
          <button
            type="button"
            onClick={() =>
              downloadText(
                `${baseName}_${safeFileName(nodeId)}_channel_vectors.csv`,
                'text/csv',
                channelVectorsToCsv(mergeEpochs(state.nodes.map((n) => n.channels)), outline),
              )
            }
          >
            チャネルのベクトルを CSV で保存
          </button>
        </p>
      )}
      {state?.status === 'ready' &&
        state.nodes.map((node, index) => (
          <div key={node.nodeId}>
            {index > 0 && (
              <p style={muted}>
                ↓ {nodeLabel(node.nodeId, outline)} は {nodeLabel(nodeId, outline)}{' '}
                の出力を直接受けます。使われていないチャネルは、この BN の weight(γ)が 0
                に近いチャネルです。
              </p>
            )}
            <NodeParameters node={node} outline={outline} />
          </div>
        ))}
    </CollapsibleSection>
  )
}

function NodeParameters({
  node,
  outline,
}: {
  readonly node: NodeData
  readonly outline: readonly GraphNodeOutline[] | null
}) {
  const names = parameterNames(node.parameters)
  if (names.length === 0) {
    return <p style={muted}>このノードにはパラメータの記録がありません。</p>
  }
  return (
    <>
      <h3>{nodeLabel(node.nodeId, outline)}</h3>
      {names.map((name) => (
        <ParameterDetail key={name} name={name} node={node} />
      ))}
    </>
  )
}

/** ヒストグラムとチャネルの推移のヒートマップの高さ(行全体) */
const HEATMAP_HEIGHT = 420

/** 2 つのヒートマップを横に並べる。1 つあたり 360px より狭くなるなら縦に並べる */
const heatmapGrid = {
  display: 'grid',
  gridTemplateColumns: 'repeat(auto-fit, minmax(360px, 1fr))',
  gap: 'var(--space-4, 24px)',
  alignItems: 'start',
} as const

function ParameterDetail({ name, node }: { readonly name: string; readonly node: NodeData }) {
  const stats = seriesOf(node.parameters, name)
  const channels = seriesOf(node.channels, name)
  const last = stats.at(-1)?.value
  if (last === undefined) return null

  const normData = stats.map(({ epoch, value }) => ({ epoch, value: value.l2Norm }))
  const nearZeroData = stats.map(({ epoch, value }) => ({ epoch, value: value.nearZeroRatio }))

  // ヒストグラム: 区間ごとの個数を、そのエポックの要素数で割った割合にする(上が大きい値)
  const binCount = Math.max(0, ...stats.map(({ value }) => value.histogram.length))
  const histogramRows = Array.from({ length: binCount }, (_, k) => {
    const bin = binCount - 1 - k
    return stats.map(({ value }) => {
      const total = value.histogram.reduce((sum, n) => sum + n, 0)
      const count = value.histogram[bin]
      return count === undefined || total === 0 ? null : count / total
    })
  })
  const histogramLabels = Array.from({ length: binCount }, (_, k) =>
    k === 0 ? '最大' : k === binCount - 1 ? '最小' : '',
  )

  // チャネルのベクトル: 縦がチャネル、横がエポック
  const channelCount = Math.max(0, ...channels.map(({ value }) => value.values.length))
  const channelRows = Array.from({ length: channelCount }, (_, c) =>
    channels.map(({ value }) => value.values[c] ?? null),
  )
  const reduction = channels.at(-1)?.value.reduction

  return (
    <div>
      <h4>
        {name}
        {last.isBuffer ? '(buffer)' : ''} [{last.shape.join(' × ')}]
      </h4>
      <p style={muted}>
        最後のエポック: ノルム {fmt(last.l2Norm)}・平均 {fmt(last.mean)}・標準偏差 {fmt(last.std)}・
        範囲 [{fmt(last.min)}, {fmt(last.max)}]・0 に近い要素 {pct(last.nearZeroRatio)}
      </p>
      <SmallLine title="ノルムの推移" data={normData} format={fmt} />
      <SmallLine title="0 に近い要素(|x| < 1e-3)の割合" data={nearZeroData} format={pct} />
      {(binCount > 0 || channelCount > 0) && (
        // ヒストグラムとチャネルの推移を横に並べる(幅が足りなければ縦に並ぶ)。
        // どちらも置き場所の幅いっぱい・同じ高さに広げて、エポックをそろえて見比べられるようにする
        <div style={heatmapGrid}>
          {binCount > 0 && (
            <div style={{ minWidth: 0 }}>
              <h5>ヒストグラムの推移</h5>
              <p style={muted}>
                区間はエポックごとに、そのエポックの [最小, 最大] を等分したものです。
              </p>
              <Heatmap
                ariaLabel={`${name} のヒストグラムの推移`}
                rowLabels={histogramLabels}
                epochs={stats.map((s) => s.epoch)}
                rows={histogramRows}
                position={colorPositionOf(histogramRows.flat(), 'linear')}
                formatValue={pct}
                legend={{
                  low: '0%',
                  high: pct(Math.max(0, ...histogramRows.flat().map((v) => v ?? 0))),
                }}
                labelWidth={48}
                fill
                plotHeight={HEATMAP_HEIGHT}
              />
            </div>
          )}
          {channelCount > 0 && (
            <div style={{ minWidth: 0 }}>
              <h5>
                {reduction === 'out_norm' ? '出力チャネルごとのノルム' : 'チャネルごとの値'}の推移
              </h5>
              <p style={muted}>縦はチャネル({channelCount} 個)、横はエポックです。</p>
              <Heatmap
                ariaLabel={`${name} のチャネルごとの推移`}
                rowLabels={Array.from({ length: channelCount }, (_, c) => `ch ${c}`)}
                epochs={channels.map((c) => c.epoch)}
                rows={channelRows}
                position={colorPositionOf(channelRows.flat(), 'linear')}
                formatValue={fmt}
                legend={legendOf(channelRows.flat())}
                labelWidth={56}
                fill
                plotHeight={HEATMAP_HEIGHT}
              />
            </div>
          )}
        </div>
      )}
    </div>
  )
}

function SmallLine({
  title,
  data,
  format,
}: {
  readonly title: string
  readonly data: readonly { readonly epoch: number; readonly value: number | null }[]
  readonly format: (value: number | null) => string
}) {
  return (
    <figure style={{ margin: 0 }}>
      <figcaption style={{ fontSize: 12 }}>{title}</figcaption>
      <ResponsiveContainer width="100%" height={160}>
        <LineChart data={[...data]}>
          <CartesianGrid stroke="var(--color-border)" />
          <XAxis dataKey="epoch" allowDecimals={false} stroke="var(--color-text-muted)" />
          <YAxis
            domain={['auto', 'auto']}
            tickFormatter={(value: number) => format(value)}
            stroke="var(--color-text-muted)"
            width={64}
          />
          <Tooltip formatter={(value) => (typeof value === 'number' ? format(value) : value)} />
          <Line
            dataKey="value"
            name={title}
            stroke="var(--chart-series-1)"
            strokeWidth={2}
            dot={false}
            isAnimationActive={false}
          />
        </LineChart>
      </ResponsiveContainer>
    </figure>
  )
}

/** ノードごとに読んだエポックの列を、エポックごとにまとめる(エポックの順。同じエポックの値はノードの順に並べる) */
function mergeEpochs<T>(
  perNode: readonly (readonly EpochValues<T>[])[],
): readonly EpochValues<T>[] {
  const byEpoch = new Map<number, T[]>()
  for (const epochs of perNode) {
    for (const { epoch, values } of epochs) {
      const list = byEpoch.get(epoch) ?? []
      list.push(...values)
      byEpoch.set(epoch, list)
    }
  }
  return [...byEpoch.entries()]
    .sort(([a], [b]) => a - b)
    .map(([epoch, values]) => ({ epoch, values }))
}

function fmt(value: number | null): string {
  if (value === null || !Number.isFinite(value)) return '—'
  const abs = Math.abs(value)
  return abs !== 0 && (abs < 1e-3 || abs >= 1e4) ? value.toExponential(2) : value.toFixed(4)
}

function pct(value: number | null): string {
  return value === null || !Number.isFinite(value) ? '—' : `${(value * 100).toFixed(1)}%`
}

function legendOf(values: readonly (number | null)[]): { low: string; high: string } {
  const finite = values.filter((v): v is number => v !== null && Number.isFinite(v))
  if (finite.length === 0) return { low: '—', high: '—' }
  return { low: fmt(Math.min(...finite)), high: fmt(Math.max(...finite)) }
}
