import { useEffect, useState } from 'react'

import type {
  EpochValues,
  GraphNodeOutline,
  LayerEpochStats,
} from '../../../entity/trained-model/layer-stats'
import { layerNodeIds } from '../../../entity/trained-model/layer-stats'
import { useDependencies } from '../../app/dependencies'

import { LayerStatsSection } from './LayerStatsSection'
import { ParameterSection } from './ParameterSection'
import { CollapsibleSection } from '../history/CollapsibleSection'

type LoadState =
  | { readonly status: 'loading' }
  | {
      readonly status: 'ready'
      readonly epochs: readonly EpochValues<LayerEpochStats>[]
      readonly outline: readonly GraphNodeOutline[] | null
    }
  | { readonly status: 'error'; readonly message: string }

/**
 * 「層ごとの状態」と「パラメータ」。層ごとの記録とモデルグラフの概要(ノードの種類・入力元)を 1 回だけ読み、両方に渡す。
 * グラフが読めなくても(構造を保存していない古いモデル)、ノードの ID だけで表示する。
 */
export function LayerSections({
  modelId,
  baseName,
}: {
  readonly modelId: string
  readonly baseName: string
}) {
  const { modelStatsApi } = useDependencies()
  const [state, setState] = useState<LoadState>({ status: 'loading' })

  useEffect(() => {
    let cancelled = false
    void Promise.all([
      modelStatsApi.getLayerStats(modelId),
      modelStatsApi.getGraphOutline(modelId),
    ]).then(([stats, outline]) => {
      if (cancelled) return
      if (!stats.ok) {
        setState({
          status: 'error',
          message: `層ごとの記録を読み込めませんでした: ${stats.error.message}`,
        })
        return
      }
      setState({ status: 'ready', epochs: stats.value, outline: outline.ok ? outline.value : null })
    })
    return () => {
      cancelled = true
    }
  }, [modelStatsApi, modelId])

  if (state.status === 'loading') return <p role="status">層ごとの記録を読み込んでいます…</p>
  if (state.status === 'error') return <p role="alert">{state.message}</p>
  if (state.epochs.length === 0) {
    return (
      <CollapsibleSection title="層ごとの状態">
        <p style={{ color: 'var(--color-text-muted)' }}>
          この学習には層ごとの記録がありません(記録を始める前の学習です)。
        </p>
      </CollapsibleSection>
    )
  }
  return (
    <>
      <LayerStatsSection epochs={state.epochs} outline={state.outline} baseName={baseName} />
      <ParameterSection
        modelId={modelId}
        nodeIds={layerNodeIds(state.epochs)}
        outline={state.outline}
        baseName={baseName}
      />
    </>
  )
}
