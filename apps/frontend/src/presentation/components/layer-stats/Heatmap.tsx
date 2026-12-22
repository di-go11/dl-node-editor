import { useEffect, useId, useRef, useState } from 'react'

/**
 * 行 × エポックのヒートマップ(SVG)。層ごとの状態・ヒストグラム・チャネルのベクトルで使う。
 *
 *   - 色は 1 つの色相(青)の明→暗。値の大小だけを表すので、虹色や 2 色は使わない
 *   - 値のない(null)マスは斜線にして、値が小さいマス(明るい色)と区別する
 *   - マスにポインタを置くと、行・エポック・値を出す(SVG の title)
 *   - onRowClick を渡すと、行の名前を押して行を選べる(選んだ行は名前を太字にし、印を付ける)
 *
 * 値 → 色の位置(0〜1)は呼ぶ側が決める(対数にするかどうかなど)。
 */

/** 青の明→暗(100 → 700 の段)。この間を線形に補う */
const RAMP = ['#cce3fd', '#9dc8f7', '#6aabf1', '#338ced', '#2370cd', '#1757ac', '#0e3d7e'] as const

function hexToRgb(hex: string): readonly [number, number, number] {
  const n = Number.parseInt(hex.slice(1), 16)
  return [(n >> 16) & 0xff, (n >> 8) & 0xff, n & 0xff]
}

/** 色の位置(0〜1)を、青の明→暗の色にする */
function rampColor(position: number): string {
  const t = Math.min(1, Math.max(0, position)) * (RAMP.length - 1)
  const i = Math.min(RAMP.length - 2, Math.floor(t))
  const f = t - i
  const a = hexToRgb(RAMP[i] ?? RAMP[0])
  const b = hexToRgb(RAMP[i + 1] ?? RAMP[6])
  const mix = a.map((c, k) => Math.round(c + ((b[k] ?? c) - c) * f))
  return `rgb(${mix.join(' ')})`
}

const LABEL_WIDTH = 180
const AXIS_HEIGHT = 20
const CELL_HEIGHT = 14
const MAX_WIDTH = 720

export type HeatmapProps = {
  readonly ariaLabel: string
  readonly rowLabels: readonly string[]
  readonly epochs: readonly number[]
  /** rows[行][エポックの添字] */
  readonly rows: readonly (readonly (number | null)[])[]
  readonly position: (value: number | null) => number | null
  readonly formatValue: (value: number | null) => string
  /** 凡例の両端の説明(例: 1e-6 / 1e-1) */
  readonly legend: { readonly low: string; readonly high: string }
  readonly selectedRows?: ReadonlySet<number>
  readonly onRowClick?: (row: number) => void
  /** 行の高さ。行が多いとき(チャネルなど)は小さくする。10 未満なら行の名前は間引いて出す */
  readonly rowHeight?: number
  /** 行の名前の欄の幅(既定 180。名前が短いときは狭くしてマスを大きくする) */
  readonly labelWidth?: number
  /**
   * 置き場所の幅いっぱいに広げる(マスの幅を置き場所の幅から決める)。
   * 指定しなければ、マスの幅は 16 まで・全体の幅は 720 までにする
   */
  readonly fill?: boolean
  /** 行全体の高さ。指定すると rowHeight の代わりに、この高さを行の数で割る */
  readonly plotHeight?: number
}

/** 要素の幅(置き場所の幅が変わったら追いかける)。測れない環境(テスト)では null */
function useElementWidth(enabled: boolean) {
  const ref = useRef<HTMLDivElement | null>(null)
  const [width, setWidth] = useState<number | null>(null)
  useEffect(() => {
    const element = ref.current
    if (!enabled || element === null || typeof ResizeObserver === 'undefined') return
    const observer = new ResizeObserver((entries) => {
      const measured = entries[0]?.contentRect.width ?? 0
      setWidth(measured > 0 ? measured : null)
    })
    observer.observe(element)
    return () => observer.disconnect()
  }, [enabled])
  return { ref, width }
}

export function Heatmap({
  ariaLabel,
  rowLabels,
  epochs,
  rows,
  position,
  formatValue,
  legend,
  selectedRows,
  onRowClick,
  rowHeight: fixedRowHeight = CELL_HEIGHT,
  labelWidth = LABEL_WIDTH,
  fill = false,
  plotHeight,
}: HeatmapProps) {
  const hatchId = useId()
  const gradientId = useId()
  const { ref: containerRef, width: containerWidth } = useElementWidth(fill)
  const columns = Math.max(1, epochs.length)
  const cellWidth =
    fill && containerWidth !== null
      ? Math.max(2, (containerWidth - labelWidth - 2) / columns)
      : Math.max(2, Math.min(16, Math.floor((MAX_WIDTH - labelWidth) / columns)))
  const rowHeight =
    plotHeight === undefined ? fixedRowHeight : Math.max(1, plotHeight / Math.max(1, rows.length))
  const width = labelWidth + cellWidth * epochs.length
  const height = AXIS_HEIGHT + rowHeight * rows.length
  const labelEvery = Math.max(1, Math.ceil(10 / rowHeight))
  // エポックの目盛りは、文字が重ならない間隔で出す(最後のエポックは必ず出す)
  const tickEvery = Math.max(1, Math.ceil(40 / cellWidth))

  return (
    <figure style={{ margin: 0 }}>
      <div ref={containerRef} style={{ overflowX: 'auto' }}>
        <svg role="img" aria-label={ariaLabel} width={width} height={height}>
          <defs>
            <pattern
              id={hatchId}
              width="4"
              height="4"
              patternUnits="userSpaceOnUse"
              patternTransform="rotate(45)"
            >
              <line x1="0" y1="0" x2="0" y2="4" stroke="var(--chart-missing)" strokeWidth="1.5" />
            </pattern>
          </defs>
          {epochs.map((epoch, column) =>
            column % tickEvery === 0 || column === epochs.length - 1 ? (
              <text
                key={epoch}
                x={labelWidth + column * cellWidth + cellWidth / 2}
                y={AXIS_HEIGHT - 6}
                textAnchor="middle"
                fontSize="10"
                fill="var(--color-text-muted)"
              >
                {epoch}
              </text>
            ) : null,
          )}
          {rows.map((row, rowIndex) => {
            const y = AXIS_HEIGHT + rowIndex * rowHeight
            const showLabel = rowIndex % labelEvery === 0
            const selected = selectedRows?.has(rowIndex) ?? false
            const label = rowLabels[rowIndex] ?? ''
            return (
              <g key={label + String(rowIndex)}>
                {showLabel && (
                  <text
                    x={labelWidth - 6}
                    y={y + Math.max(rowHeight, 10) - 3}
                    textAnchor="end"
                    fontSize="11"
                    fontWeight={selected ? 700 : 400}
                    fill="var(--color-text)"
                    style={onRowClick === undefined ? undefined : { cursor: 'pointer' }}
                    role={onRowClick === undefined ? undefined : 'button'}
                    aria-pressed={onRowClick === undefined ? undefined : selected}
                    tabIndex={onRowClick === undefined ? undefined : 0}
                    onClick={onRowClick === undefined ? undefined : () => onRowClick(rowIndex)}
                    onKeyDown={
                      onRowClick === undefined
                        ? undefined
                        : (event) => {
                            if (event.key === 'Enter' || event.key === ' ') {
                              event.preventDefault()
                              onRowClick(rowIndex)
                            }
                          }
                    }
                  >
                    {selected ? '● ' : ''}
                    {label.length > 26 ? `${label.slice(0, 25)}…` : label}
                    <title>{label}</title>
                  </text>
                )}
                {row.map((value, column) => {
                  const p = position(value)
                  return (
                    <rect
                      key={column}
                      x={labelWidth + column * cellWidth}
                      y={y}
                      // 幅に合わせて広げたとき(端数のある幅)は、マスの間に隙間が出ないよう少し重ねる
                      width={fill ? cellWidth + 0.5 : cellWidth}
                      height={rowHeight > 4 ? rowHeight - 1 : rowHeight}
                      fill={p === null ? `url(#${hatchId})` : rampColor(p)}
                    >
                      <title>{`${label} / エポック ${epochs[column] ?? ''}: ${formatValue(value)}`}</title>
                    </rect>
                  )
                })}
              </g>
            )
          })}
        </svg>
      </div>
      {/* 凡例は、マスの並ぶ部分(行の名前の欄を除く)の下の中央に置く */}
      <figcaption
        style={{
          display: 'flex',
          flexWrap: 'wrap',
          justifyContent: 'center',
          alignItems: 'center',
          gap: 8,
          fontSize: 12,
          marginTop: 4,
          marginLeft: labelWidth,
          width: cellWidth * epochs.length,
          minWidth: 'max-content',
        }}
      >
        <span>{legend.low}</span>
        <svg width="120" height="10" aria-hidden="true">
          <defs>
            <linearGradient id={gradientId}>
              {RAMP.map((color, i) => (
                <stop key={color} offset={i / (RAMP.length - 1)} stopColor={color} />
              ))}
            </linearGradient>
          </defs>
          <rect width="120" height="10" fill={`url(#${gradientId})`} />
        </svg>
        <span>{legend.high}</span>
        <svg width="14" height="10" aria-hidden="true">
          <rect width="14" height="10" fill={`url(#${hatchId})`} stroke="var(--color-border)" />
        </svg>
        <span>値なし</span>
      </figcaption>
    </figure>
  )
}
