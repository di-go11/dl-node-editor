import { useEffect, useRef, useState } from 'react'
import type { Config, Data, Layout } from 'plotly.js-dist-min'

/**
 * plotly.js のグラフ 1 枚。plotly は大きい(約 4 MB)ので、この部品が初めて描かれるときに読み込む
 * (ほかの画面の読み込みを遅くしない)。3 次元の回転・拡大と、点のツールチップは plotly の機能を使う。
 */
export function PlotlyChart({
  data,
  layout,
  label,
  height = 480,
}: {
  readonly data: readonly Data[]
  readonly layout: Partial<Layout>
  /** 読み上げ用の説明(グラフの中身は表と CSV でも見られる) */
  readonly label: string
  readonly height?: number
}) {
  const ref = useRef<HTMLDivElement | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const element = ref.current
    if (element === null) return
    let cancelled = false
    let purge: ((root: HTMLElement) => void) | null = null
    const config: Partial<Config> = {
      responsive: true,
      displaylogo: false,
      toImageButtonOptions: { format: 'png', scale: 2 },
    }
    import('plotly.js-dist-min')
      .then(async (module) => {
        if (cancelled) return
        const Plotly = module.default
        purge = Plotly.purge
        await Plotly.react(element, [...data], { ...layout, height }, config)
      })
      .catch((e: unknown) => {
        if (!cancelled) setError(e instanceof Error ? e.message : String(e))
      })
    return () => {
      cancelled = true
      purge?.(element)
    }
  }, [data, layout, height])

  return (
    <figure aria-label={label} style={{ margin: 0 }}>
      {error === null ? null : <p role="alert">グラフを描けませんでした: {error}</p>}
      <div ref={ref} style={{ width: '100%', minHeight: height }} />
    </figure>
  )
}
