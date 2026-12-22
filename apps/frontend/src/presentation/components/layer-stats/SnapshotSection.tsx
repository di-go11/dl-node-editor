import { useCallback, useEffect, useState } from 'react'

import type { WeightSnapshotList } from '../../../entity/trained-model/layer-stats'
import { formatBytes, snapshotReasons } from '../../../entity/trained-model/layer-stats'
import { useDependencies } from '../../app/dependencies'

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
}: {
  readonly modelId: string
  readonly running: boolean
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
    <section aria-label="スナップショット">
      <h2>スナップショット</h2>
      {state.status === 'loading' && <p role="status">読み込んでいます…</p>}
      {state.status === 'error' && <p role="alert">{state.message}</p>}
      {removeError !== null && <p role="alert">{removeError}</p>}
      {state.status === 'ready' &&
        (state.list.snapshots.length === 0 ? (
          <p style={{ color: 'var(--color-text-muted)' }}>保存したスナップショットはありません。</p>
        ) : (
          <>
            <p>
              {state.list.snapshots.length} 個・合計 {formatBytes(state.list.totalBytes)}
            </p>
            <table>
              <thead>
                <tr>
                  <th scope="col">エポック</th>
                  <th scope="col">理由</th>
                  <th scope="col">精度</th>
                  <th scope="col">大きさ</th>
                </tr>
              </thead>
              <tbody>
                {state.list.snapshots.map((snapshot) => (
                  <tr key={snapshot.epoch}>
                    <td style={{ textAlign: 'right' }}>{snapshot.epoch}</td>
                    <td>{snapshotReasons(snapshot)}</td>
                    <td>{snapshot.precision}</td>
                    <td style={{ textAlign: 'right' }}>{formatBytes(snapshot.bytes)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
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
    </section>
  )
}
