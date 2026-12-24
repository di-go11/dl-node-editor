import { useEffect, useState } from 'react'
import { Link } from 'react-router'

import type { ApiError } from '../../application/ports/api-result'
import type { TrainedModelSummary } from '../../entity/trained-model/trained-model'
import { IMAGE_TASK_TYPES } from '../../entity/training/data-spec'
import { TRAINING_STATUS_LABELS } from '../../entity/training/progress'
import { useDependencies } from '../app/dependencies'

import styles from './TrainedModelPage.module.css'

/**
 * 学習済みモデルの一覧画面(/models。issue doc 作業 7)。
 *
 *   [← エディタ]  モデル一覧
 *   名前 | タスク | 最終学習日時 | 状態 | 完了エポック数 | [パラメータ一覧&学習再開] / [学習の記録] / [削除]
 *
 * 学習済みのモデルを一覧にし、選ぶと詳細画面(/models/:modelId)に移る。
 * エディタの文書(グラフや学習設定)は使わない。再開するモデルの構造はサーバーが持っている。
 *
 * ## 削除(docs/issues/2026-12-09/重みファイルとデータセットの削除.md)
 *
 * [削除] を押すと確認を出し、消えるもの(重みファイルと学習の記録)を示してから消す。
 * 消せたら一覧を読み直す。
 *
 * 学習中のモデルはサーバーが止めないので、画面で止める。判定は最後の run の状態(lastRun.status)で行う。
 * api が学習中に落ちて running のまま残ったモデルも消せなくなるが、起動時に直す処理(別 issue)で解消する前提。
 */

type ListState =
  | { readonly status: 'loading' }
  | { readonly status: 'ready'; readonly models: readonly TrainedModelSummary[] }
  | { readonly status: 'error'; readonly error: ApiError }

/** 削除の確認と、その実行の状態 */
type RemoveState =
  | { readonly status: 'idle' }
  | { readonly status: 'confirming'; readonly model: TrainedModelSummary }
  | { readonly status: 'removing'; readonly model: TrainedModelSummary }
  | { readonly status: 'failed'; readonly model: TrainedModelSummary; readonly error: ApiError }

/** 学習中のモデルは消さない(サーバーは判定しないので画面で止める) */
function isTraining(model: TrainedModelSummary): boolean {
  return model.lastRun.status === 'running'
}

export function TrainedModelListPage() {
  const { trainedModelApi } = useDependencies()
  const [state, setState] = useState<ListState>({ status: 'loading' })
  const [removeState, setRemoveState] = useState<RemoveState>({ status: 'idle' })
  // 増やすと一覧を読み直す(削除のあと)
  const [reloadKey, setReloadKey] = useState(0)

  useEffect(() => {
    // 取得の途中で画面が外れたら、結果を捨てる(外れた部品の state を書き換えないため)
    let cancelled = false
    void trainedModelApi.list().then((result) => {
      if (cancelled) return
      setState(
        result.ok
          ? { status: 'ready', models: result.value }
          : { status: 'error', error: result.error },
      )
    })
    return () => {
      cancelled = true
    }
  }, [trainedModelApi, reloadKey])

  const remove = async (model: TrainedModelSummary) => {
    setRemoveState({ status: 'removing', model })
    const result = await trainedModelApi.remove(model.modelId)
    if (result.ok) {
      setRemoveState({ status: 'idle' })
      setReloadKey((key) => key + 1)
      return
    }
    // 失敗しても確認は閉じない。もう一度押せば、残りを消せる(重みの削除は冪等)
    setRemoveState({ status: 'failed', model, error: result.error })
    // 重みだけ消えて DB が残った、などで一覧の内容が変わっているかもしれない
    setReloadKey((key) => key + 1)
  }

  return (
    <div className={styles.page}>
      <header className={styles.header}>
        <Link to="/" className={styles.back}>
          ← エディタ
        </Link>
        <h1 className={styles.title}>モデル一覧</h1>
      </header>

      <main className={styles.main}>
        {removeState.status !== 'idle' && (
          <RemoveConfirmation
            state={removeState}
            onConfirm={(model) => void remove(model)}
            onCancel={() => setRemoveState({ status: 'idle' })}
          />
        )}
        {state.status === 'loading' && <p role="status">学習済みモデルを読み込んでいます…</p>}
        {state.status === 'error' && (
          <p role="alert" className={styles.error}>
            学習済みモデルの一覧を取得できませんでした: {state.error.message}
          </p>
        )}
        {state.status === 'ready' && state.models.length === 0 && (
          <p className={styles.muted}>
            学習済みのモデルはまだありません。エディタの [学習開始]
            から学習すると、ここに表示されます。
          </p>
        )}
        {state.status === 'ready' && state.models.length > 0 && (
          <ModelTable
            models={state.models}
            // 削除の確認中・実行中は、別のモデルの削除を始めない
            removeDisabled={removeState.status !== 'idle'}
            onRemove={(model) => setRemoveState({ status: 'confirming', model })}
          />
        )}
      </main>
    </div>
  )
}

function RemoveConfirmation({
  state,
  onConfirm,
  onCancel,
}: {
  readonly state: Exclude<RemoveState, { status: 'idle' }>
  readonly onConfirm: (model: TrainedModelSummary) => void
  readonly onCancel: () => void
}) {
  const { model } = state
  const removing = state.status === 'removing'
  return (
    <section
      role="alertdialog"
      aria-labelledby="remove-model-title"
      aria-describedby="remove-model-description"
      className={styles.confirm}
    >
      <h2 id="remove-model-title" className={styles.confirmTitle}>
        モデル「{model.modelName}」を削除しますか?
      </h2>
      <p id="remove-model-description">
        重みファイル(best /
        last)と、学習の記録を削除します。削除後は元に戻すことはできません、また学習の再開もできなくなります。
      </p>
      {state.status === 'failed' && (
        <p role="alert" className={styles.error}>
          削除できませんでした: {state.error.message}
        </p>
      )}
      <div className={styles.confirmButtons}>
        <button
          type="button"
          className={styles.danger}
          disabled={removing}
          onClick={() => onConfirm(model)}
        >
          {removing ? '削除しています…' : '削除する'}
        </button>
        <button type="button" disabled={removing} onClick={onCancel}>
          キャンセル
        </button>
      </div>
    </section>
  )
}

function ModelTable({
  models,
  removeDisabled,
  onRemove,
}: {
  readonly models: readonly TrainedModelSummary[]
  readonly removeDisabled: boolean
  readonly onRemove: (model: TrainedModelSummary) => void
}) {
  return (
    <table className={styles.table} aria-label="学習済みモデル">
      <thead>
        <tr>
          <th scope="col">モデル名</th>
          <th scope="col">タスク</th>
          <th scope="col">最終学習日時</th>
          <th scope="col">状態</th>
          <th scope="col" className={styles.number}>
            完了エポック数
          </th>
          <th scope="col">
            <span className={styles.muted}>操作</span>
          </th>
          <th scope="col" className={styles.hazard}>
            削除
          </th>
        </tr>
      </thead>
      <tbody>
        {models.map((model) => (
          <tr key={model.modelId}>
            <td>{model.modelName}</td>
            <td>{IMAGE_TASK_TYPES[model.task].label}</td>
            <td>{formatDateTime(model.lastRun.startedAt)}</td>
            <td>
              {TRAINING_STATUS_LABELS[model.lastRun.status]}
              {model.lastRun.failureReason !== null && (
                <span className={styles.reason}>{model.lastRun.failureReason}</span>
              )}
            </td>
            <td className={styles.number}>{model.completedEpochs}</td>
            <td>
              <div className={styles.rowActions}>
                {model.resumable ? (
                  <Link
                    to={`/models/${encodeURIComponent(model.modelId)}`}
                    className={styles.rowLink}
                  >
                    パラメータ一覧&学習再開
                  </Link>
                ) : (
                  <span className={styles.muted} title="モデル構造が保存されていない古いモデルです">
                    再開できません
                  </span>
                )}
                {/* 学習の記録(グラフと表)は、再開できない古いモデルでも見られる */}
                <Link
                  to={`/models/${encodeURIComponent(model.modelId)}/history`}
                  className={styles.rowLink}
                >
                  学習の記録
                </Link>
              </div>
            </td>
            <td>
              <RemoveButton
                model={model}
                disabled={removeDisabled}
                onRemove={() => onRemove(model)}
              />
            </td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

function RemoveButton({
  model,
  disabled,
  onRemove,
}: {
  readonly model: TrainedModelSummary
  readonly disabled: boolean
  readonly onRemove: () => void
}) {
  const training = isTraining(model)
  const reasonId = `remove-disabled-${model.modelId}`
  return (
    <>
      <button
        type="button"
        className={styles.linkButton}
        aria-label={`${model.modelName} を削除`}
        disabled={disabled || training}
        aria-describedby={training ? reasonId : undefined}
        onClick={onRemove}
      >
        削除
      </button>
      {training && (
        <span id={reasonId} className={styles.reason}>
          学習中のため削除できません
        </span>
      )}
    </>
  )
}

/**
 * サーバーの日時(UTC の文字列)を、利用者の地域の時刻で表示する。
 * 読めない形ならそのまま出す(表示のためだけなので、失敗にはしない)
 */
function formatDateTime(value: string): string {
  const date = new Date(value)
  return Number.isNaN(date.getTime()) ? value : date.toLocaleString()
}
