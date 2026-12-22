import { useId, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import type {
  EpochValues,
  GraphNodeOutline,
  LayerEpochStats,
  LayerStatMetric,
} from '../../../entity/trained-model/layer-stats'
import {
  colorPositionOf,
  isLayerStatMetric,
  LAYER_STAT_METRICS,
  layerHeatmap,
  layerStatsToCsv,
  nodeLabel,
  nonfiniteWarnings,
} from '../../../entity/trained-model/layer-stats'
import { downloadText } from '../history/export-files'

import { Heatmap } from './Heatmap'

/** 折れ線で同時に見られるノードの数(系列の色の数。色は巡回させない) */
const MAX_SELECTED = 8

function formatStat(value: number | null, scale: 'log' | 'linear'): string {
  if (value === null || !Number.isFinite(value)) return '—'
  return scale === 'log' ? value.toExponential(2) : value.toFixed(4)
}

/**
 * 学習の記録の画面の「層ごとの状態」。
 *
 *   [値 ▼]  [CSV で保存]
 *   ヒートマップ(縦: ノードの実行順・入力側が上、横: エポック、色: 値。log の値は log10)
 *   選んだノードの推移(折れ線。ヒートマップのノード名を押して選ぶ。最大 8 つ)
 *   最後のエポックの値(棒。横: ノードの実行順)
 *
 * 勾配消失は、ヒートマップで「下(出力側)は濃く、上(入力側)ほど薄い」帯として見える。
 */
export function LayerStatsSection({
  epochs,
  outline,
  baseName,
}: {
  readonly epochs: readonly EpochValues<LayerEpochStats>[]
  readonly outline: readonly GraphNodeOutline[] | null
  readonly baseName: string
}) {
  const [metric, setMetric] = useState<LayerStatMetric>('gradNormMean')
  // 選んだノード。添字が色の枠(選んだ順に空いている枠に入る。外しても他のノードの色は変わらない)
  const [slots, setSlots] = useState<readonly (string | null)[]>(() =>
    Array.from({ length: MAX_SELECTED }, () => null),
  )
  const selectId = useId()

  const definition = LAYER_STAT_METRICS[metric]
  const heatmap = layerHeatmap(epochs, metric)
  const position = colorPositionOf(heatmap.rows.flat(), definition.scale)
  const finite = heatmap.rows.flat().filter((v): v is number => v !== null && Number.isFinite(v))
  const usable = definition.scale === 'log' ? finite.filter((v) => v > 0) : finite
  const format = (value: number | null) => formatStat(value, definition.scale)
  const warnings = nonfiniteWarnings(epochs)
  const labels = heatmap.nodeIds.map((id) => nodeLabel(id, outline))

  const selectedRows = new Set(
    slots.flatMap((nodeId) => {
      const row = nodeId === null ? -1 : heatmap.nodeIds.indexOf(nodeId)
      return row < 0 ? [] : [row]
    }),
  )

  const toggleRow = (row: number) => {
    const nodeId = heatmap.nodeIds[row]
    if (nodeId === undefined) return
    setSlots((current) => {
      const index = current.indexOf(nodeId)
      if (index >= 0) return current.map((v, i) => (i === index ? null : v))
      const free = current.indexOf(null)
      // 枠が埋まっていれば、選べない(先にどれかを外す)
      if (free < 0) return current
      return current.map((v, i) => (i === free ? nodeId : v))
    })
  }

  // 対数目盛では 0 以下を描けない。その点は線を切る
  const plottable = (value: number | null) =>
    value === null || !Number.isFinite(value) || (definition.scale === 'log' && value <= 0)
      ? null
      : value

  const lineData = heatmap.epochs.map((epoch, column) => {
    const point: Record<string, number | null> = { epoch }
    slots.forEach((nodeId) => {
      if (nodeId === null) return
      const row = heatmap.nodeIds.indexOf(nodeId)
      point[nodeId] = plottable(heatmap.rows[row]?.[column] ?? null)
    })
    return point
  })

  const lastColumn = heatmap.epochs.length - 1
  const lastEpoch = heatmap.epochs[lastColumn]
  const barData = heatmap.nodeIds.map((nodeId, row) => ({
    node: nodeLabel(nodeId, outline),
    value: plottable(heatmap.rows[row]?.[lastColumn] ?? null),
  }))

  const yAxis = (
    <YAxis
      scale={definition.scale === 'log' ? 'log' : 'auto'}
      domain={['auto', 'auto']}
      allowDataOverflow={definition.scale === 'log'}
      tickFormatter={(value: number) =>
        definition.scale === 'log' ? value.toExponential(0) : value.toFixed(2)
      }
      stroke="var(--color-text-muted)"
      width={64}
    />
  )

  return (
    <section aria-label="層ごとの状態">
      <h2>層ごとの状態</h2>
      {warnings.length > 0 && (
        <div role="alert" style={{ color: 'var(--color-warning)' }}>
          <strong>⚠ 勾配に NaN / Inf があったバッチがあります。</strong>
          <ul>
            {warnings.slice(0, 10).map((w) => (
              <li key={`${w.nodeId}:${w.epoch}`}>
                {nodeLabel(w.nodeId, outline)}・エポック {w.epoch}: {w.batches} バッチ
              </li>
            ))}
            {warnings.length > 10 && <li>ほか {warnings.length - 10} 件(CSV に全件あります)</li>}
          </ul>
        </div>
      )}
      <label htmlFor={selectId}>値 </label>
      <select
        id={selectId}
        value={metric}
        onChange={(event) => {
          if (isLayerStatMetric(event.target.value)) setMetric(event.target.value)
        }}
      >
        {Object.entries(LAYER_STAT_METRICS).map(([key, def]) => (
          <option key={key} value={key}>
            {def.label}
          </option>
        ))}
      </select>{' '}
      <button
        type="button"
        onClick={() =>
          downloadText(`${baseName}_layer_stats.csv`, 'text/csv', layerStatsToCsv(epochs, outline))
        }
      >
        CSV で保存
      </button>
      <p style={{ color: 'var(--color-text-muted)' }}>
        {definition.help}
        {definition.scale === 'log' ? ' 色は対数(log10)です。' : ''}
        ノードの名前を押すと、下の折れ線に加えます(最大 {MAX_SELECTED} つ)。
      </p>
      <Heatmap
        ariaLabel={`${definition.label}のヒートマップ`}
        rowLabels={labels}
        epochs={heatmap.epochs}
        rows={heatmap.rows}
        position={position}
        formatValue={format}
        legend={{
          low: usable.length === 0 ? '—' : format(Math.min(...usable)),
          high: usable.length === 0 ? '—' : format(Math.max(...usable)),
        }}
        selectedRows={selectedRows}
        onRowClick={toggleRow}
      />
      <h3>選んだノードの推移</h3>
      {selectedRows.size === 0 ? (
        <p style={{ color: 'var(--color-text-muted)' }}>
          ヒートマップのノードの名前を押すと、ここに推移を描きます。
        </p>
      ) : (
        <ResponsiveContainer width="100%" height={260}>
          <LineChart data={lineData}>
            <CartesianGrid stroke="var(--color-border)" />
            <XAxis dataKey="epoch" allowDecimals={false} stroke="var(--color-text-muted)" />
            {yAxis}
            <Tooltip formatter={(value) => (typeof value === 'number' ? format(value) : value)} />
            <Legend />
            {slots.map((nodeId, slot) =>
              nodeId === null ? null : (
                <Line
                  key={nodeId}
                  // ID に「.」があると recharts がパスとして読むので、関数で取り出す
                  dataKey={(point: Record<string, number | null>) => point[nodeId] ?? null}
                  name={nodeLabel(nodeId, outline)}
                  stroke={`var(--chart-series-${slot + 1})`}
                  strokeWidth={2}
                  dot={false}
                  isAnimationActive={false}
                />
              ),
            )}
          </LineChart>
        </ResponsiveContainer>
      )}
      {lastEpoch !== undefined && (
        <>
          <h3>
            最後のエポック({lastEpoch})の{definition.label}
          </h3>
          <ResponsiveContainer width="100%" height={240}>
            <BarChart data={barData}>
              <CartesianGrid stroke="var(--color-border)" vertical={false} />
              <XAxis dataKey="node" tick={false} stroke="var(--color-text-muted)" />
              {yAxis}
              <Tooltip formatter={(value) => (typeof value === 'number' ? format(value) : value)} />
              <Bar
                dataKey="value"
                name={definition.label}
                fill="var(--chart-series-1)"
                radius={[4, 4, 0, 0]}
                isAnimationActive={false}
              />
            </BarChart>
          </ResponsiveContainer>
          <p style={{ color: 'var(--color-text-muted)', fontSize: 12 }}>
            横軸はノードの実行順(左が入力側)。棒にポインタを置くとノードの名前が出ます。
          </p>
        </>
      )}
    </section>
  )
}
