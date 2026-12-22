import { useCallback, useEffect, useState } from 'react'

import type { WeightSnapshotList } from '../../../entity/trained-model/layer-stats'
import { useDependencies } from '../../app/dependencies'

import { SnapshotTable } from './SnapshotTable'
import { CollapsibleSection } from '../history/CollapsibleSection'

type LoadState =
  | { readonly status: 'loading' }
  | { readonly status: 'ready'; readonly list: WeightSnapshotList }
  | { readonly status: 'error'; readonly message: string }

/**
 * 学習の記録の画面の「スナップショット」。保存した重みのスナップショットの一覧と合計の大きさ、削除のボタン。
 * 削除するとファイルと一覧が消える(best / last の重みと、層ごとの記録は残る)。
 * 学習中のモデルでは消せない(サーバーは判定しないので、画面でボタンを押せなくする)。
 */
export function SnapshotSection({
  modelId,
  running,
  baseName,
}: {
  readonly modelId: string
  readonly running: boolean
  /** CSV のファイル名の先頭(モデル名) */
  readonly baseName: string
}) {
  const { modelStatsApi } = useDependencies()
  const [state, setState] = useState<LoadState>({ status: 'loading' })
  const [confirming, setConfirming] = useState(false)
  const [removing, setRemoving] = useState(false)
  const [removeError, setRemoveError] = useState<string | null>(null)

  const load = useCallback(
    (isCancelled: () => boolean) => {
      void modelStatsApi.getSnapshots(modelId).then((result) => {
        if (isCancelled()) return
        setState(
          result.ok
            ? { status: 'ready', list: result.value }
            : {
                status: 'error',
                message: `スナップショットの一覧を読み込めませんでした: ${result.error.message}`,
              },
        )
      })
    },
    [modelStatsApi, modelId],
  )

  useEffect(() => {
    let cancelled = false
    load(() => cancelled)
    return () => {
      cancelled = true
    }
  }, [load])

  const remove = async () => {
    setRemoving(true)
    const result = await modelStatsApi.removeSnapshots(modelId)
    setRemoving(false)
    setConfirming(false)
    if (!result.ok) {
      setRemoveError(result.error.message)
      return
    }
    setRemoveError(null)
    load(() => false)
  }

  return (
    <CollapsibleSection title="スナップショット">
      {state.status === 'loading' && <p role="status">読み込んでいます…</p>}
      {state.status === 'error' && <p role="alert">{state.message}</p>}
      {removeError !== null && <p role="alert">{removeError}</p>}
      {state.status === 'ready' &&
        (state.list.snapshots.length === 0 ? (
          <p style={{ color: 'var(--color-text-muted)' }}>保存したスナップショットはありません。</p>
        ) : (
          <>
            <SnapshotTable list={state.list} baseName={baseName} />
            {confirming ? (
              <div role="alertdialog" aria-label="スナップショットの削除の確認">
                <p>
                  スナップショットをすべて削除します。best / last の重みと、層ごとの記録は残ります。
                </p>
                <button type="button" onClick={() => void remove()} disabled={removing}>
                  削除する
                </button>{' '}
                <button type="button" onClick={() => setConfirming(false)} disabled={removing}>
                  やめる
                </button>
              </div>
            ) : (
              <button
                type="button"
                onClick={() => setConfirming(true)}
                disabled={running}
                title={running ? '学習中のモデルのスナップショットは削除できません' : undefined}
              >
                スナップショットを削除
              </button>
            )}
          </>
        ))}
    </CollapsibleSection>
  )
}
