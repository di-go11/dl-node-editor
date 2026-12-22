import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'

import type { GradNormPoint } from '../../../entity/trained-model/history'

/**
 * モデル全体の勾配ノルム ‖∇θ‖₂ の推移(エポック内のバッチの平均と最大)。縦軸は対数目盛。
 * 最大が平均より桁違いに大きいエポックは、突発的に大きい勾配(発散の前兆)があった。
 * 値のないエポック(記録する前・NaN / Inf だけ)は線を切る。
 */
export function GradNormChart({
  points,
  height = 240,
}: {
  readonly points: readonly GradNormPoint[]
  readonly height?: number
}) {
  const positive = (value: number | null) =>
    value === null || !Number.isFinite(value) || value <= 0 ? null : value
  const data = points.map((point) => ({
    epoch: point.epoch,
    mean: positive(point.mean),
    max: positive(point.max),
  }))
  return (
    <ResponsiveContainer width="100%" height={height}>
      <LineChart data={data}>
        <CartesianGrid stroke="var(--color-border)" />
        <XAxis dataKey="epoch" allowDecimals={false} stroke="var(--color-text-muted)" />
        <YAxis
          scale="log"
          domain={['auto', 'auto']}
          allowDataOverflow
          tickFormatter={(value: number) => value.toExponential(0)}
          stroke="var(--color-text-muted)"
          width={64}
        />
        <Tooltip
          formatter={(value) => (typeof value === 'number' ? value.toExponential(3) : value)}
        />
        <Legend />
        <Line
          dataKey="mean"
          name="grad_norm_mean"
          stroke="var(--chart-series-1)"
          strokeWidth={2}
          dot={false}
          isAnimationActive={false}
        />
        <Line
          dataKey="max"
          name="grad_norm_max"
          stroke="var(--chart-series-2)"
          strokeWidth={2}
          dot={false}
          isAnimationActive={false}
        />
      </LineChart>
    </ResponsiveContainer>
  )
}
