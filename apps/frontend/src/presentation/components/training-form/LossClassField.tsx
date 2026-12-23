import { useId, useState } from 'react'

import type { LossKind } from '../../../entity/training/loss'
import type { LossClassSettings } from '../../../entity/training/loss-classes'
import {
  DEFAULT_CLASS_ALPHA,
  DEFAULT_CLASS_WEIGHT,
  LOSS_CLASS_FIELD,
} from '../../../entity/training/loss-classes'
import type { DatasetClassesState } from '../dataset/use-dataset-classes'

import styles from './LossClassField.module.css'

/**
 * 損失のクラスごとの値の入力(docs/issues/2026-12-23/損失のクラスごとの重みと除外.md)。
 * 損失の欄(VariantField)の下に、選んだ損失に合わせた表を出す。
 *
 *   CrossEntropy … 「クラスごとの重みを使う」と、クラスごとの重み
 *   Dice / Combo … クラスごとの「平均から外す」
 *   Focal        … 「クラスごとの α を使う」と、クラスごとの α
 *
 * 行の名前はデータセットのクラス名(GET /datasets/{dataset_id}/classes)。
 * クラス名が分からない(学習再開・取得の失敗)ときは、入っている値の数だけ「クラス 0」のように並べる。
 */

export type LossClassFieldProps = {
  readonly kind: LossKind
  readonly value: LossClassSettings
  readonly onChange: (update: (value: LossClassSettings) => LossClassSettings) => void
  readonly classes: DatasetClassesState
  /** 整合性チェックの問題(範囲外・クラス数との食い違い) */
  readonly messages: readonly string[]
}

export function LossClassField({ kind, value, onChange, classes, messages }: LossClassFieldProps) {
  const field = LOSS_CLASS_FIELD[kind]
  if (field === null) return null

  const classNames = classes.status === 'ready' ? classes.classes : null
  const status = statusMessage(classes)

  return (
    <div className={styles.root}>
      {field === 'excluded_classes' ? (
        <ExcludedClasses
          excluded={value.excludedClasses}
          classNames={classNames}
          onChange={(excludedClasses) => onChange((current) => ({ ...current, excludedClasses }))}
        />
      ) : (
        <ClassValues
          label={field === 'class_weights' ? 'クラスごとの重みを使う' : 'クラスごとの α を使う'}
          help={
            field === 'class_weights'
              ? '画素の多いクラス(背景など)の重みを下げると、少ないクラスを学びやすくなります。平均は Σ 重み × loss ÷ Σ 重み です。'
              : 'クラスごとの α を掛けます(0 以上 1 以下)。使うときは、上の α は使いません。'
          }
          values={field === 'class_weights' ? value.classWeights : value.classAlpha}
          defaultValue={field === 'class_weights' ? DEFAULT_CLASS_WEIGHT : DEFAULT_CLASS_ALPHA}
          max={field === 'class_alpha' ? 1 : undefined}
          classNames={classNames}
          onChange={(values) =>
            onChange((current) =>
              field === 'class_weights'
                ? { ...current, classWeights: values }
                : { ...current, classAlpha: values },
            )
          }
        />
      )}
      {status !== null && <p className={styles.note}>{status}</p>}
      {messages.map((message) => (
        <p key={message} className={styles.error}>
          {message}
        </p>
      ))}
    </div>
  )
}

function statusMessage(classes: DatasetClassesState): string | null {
  switch (classes.status) {
    case 'unavailable':
      return classes.reason ?? 'データセットを選ぶと、クラス名が出ます。'
    case 'loading':
      return 'クラス名を取得しています…'
    case 'error':
      return `クラス名を取得できませんでした: ${classes.message}`
    case 'ready':
      return null
  }
}

/** 行の名前。クラス名が分からなければ「クラス 0」 */
function classLabel(classNames: readonly string[] | null, id: number): string {
  return classNames?.[id] ?? `クラス ${id}`
}

// ------------------------------------------------------------
// 重み・α(CrossEntropy / Focal)
// ------------------------------------------------------------

function ClassValues({
  label,
  help,
  values,
  defaultValue,
  max,
  classNames,
  onChange,
}: {
  readonly label: string
  readonly help: string
  readonly values: readonly number[] | null
  readonly defaultValue: number
  readonly max: number | undefined
  readonly classNames: readonly string[] | null
  readonly onChange: (values: readonly number[] | null) => void
}) {
  const checkboxId = useId()
  // 「使う」にするには、クラスの数が分かっている必要がある
  const canEnable = classNames !== null && classNames.length > 0
  const sizeMismatch = values !== null && classNames !== null && values.length !== classNames.length

  return (
    <>
      <div className={styles.toggle}>
        <input
          id={checkboxId}
          type="checkbox"
          checked={values !== null}
          disabled={values === null && !canEnable}
          onChange={(event) => {
            if (!event.target.checked) onChange(null)
            else if (classNames !== null) onChange(classNames.map(() => defaultValue))
          }}
        />
        <label htmlFor={checkboxId}>{label}</label>
      </div>
      <p className={styles.help}>{help}</p>
      {values !== null && (
        <table className={styles.table}>
          <thead>
            <tr>
              <th scope="col">ID</th>
              <th scope="col">クラス</th>
              <th scope="col">値</th>
            </tr>
          </thead>
          <tbody>
            {values.map((current, id) => (
              <tr key={id}>
                <td className={styles.id}>{id}</td>
                <td>{classLabel(classNames, id)}</td>
                <td>
                  <NumberCell
                    key={id}
                    value={current}
                    max={max}
                    label={`${classLabel(classNames, id)} の値`}
                    onCommit={(next) => onChange(values.map((v, i) => (i === id ? next : v)))}
                  />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {sizeMismatch && classNames !== null && (
        <button
          type="button"
          className={styles.button}
          onClick={() => onChange(classNames.map((_, id) => values[id] ?? defaultValue))}
        >
          クラス数({classNames.length})に合わせる
        </button>
      )}
    </>
  )
}

/**
 * 数値の入力欄。入力途中の文字は手元に持ち、有限の数値として読めたときだけ設定に入れる
 * (空欄や「0.」の途中で NaN を設定に入れない)
 */
function NumberCell({
  value,
  max,
  label,
  onCommit,
}: {
  readonly value: number
  readonly max: number | undefined
  readonly label: string
  readonly onCommit: (value: number) => void
}) {
  const [draft, setDraft] = useState(String(value))
  // 値が外から変わったら(クラス数に合わせる・保存ファイルの読み込み)、入力途中の文字を合わせる。
  // 自分が入れた値(「0.」→ 0 など)では、入力途中の文字を残す
  const [seen, setSeen] = useState(value)
  if (value !== seen) {
    setSeen(value)
    if (Number(draft) !== value) setDraft(String(value))
  }
  const parsed = draft.trim() === '' ? Number.NaN : Number(draft)
  const valid = Number.isFinite(parsed) && parsed >= 0 && (max === undefined || parsed <= max)

  return (
    <input
      type="number"
      className={styles.number}
      aria-label={label}
      aria-invalid={!valid}
      min={0}
      max={max}
      step="any"
      value={draft}
      onChange={(event) => {
        setDraft(event.target.value)
        const next = Number(event.target.value)
        if (event.target.value.trim() !== '' && Number.isFinite(next)) onCommit(next)
      }}
    />
  )
}

// ------------------------------------------------------------
// 平均から外すクラス(Dice / Combo)
// ------------------------------------------------------------

function ExcludedClasses({
  excluded,
  classNames,
  onChange,
}: {
  readonly excluded: readonly number[]
  readonly classNames: readonly string[] | null
  readonly onChange: (excluded: readonly number[]) => void
}) {
  // クラス名が分からなければ、外しているクラスだけを並べる(外すのをやめることはできる)
  const ids =
    classNames !== null ? classNames.map((_, id) => id) : [...excluded].sort((a, b) => a - b)

  return (
    <>
      <p className={styles.help}>
        チェックしたクラスを Dice の平均から外します。画素の大半を占める背景を外すと、物体のクラスの
        Dice だけを平均します。外したクラスも softmax を通してほかのクラスの確率に効き、Combo では
        Cross Entropy の項に残ります。
      </p>
      {ids.length > 0 && (
        <table className={styles.table}>
          <thead>
            <tr>
              <th scope="col">ID</th>
              <th scope="col">クラス</th>
              <th scope="col">平均から外す</th>
            </tr>
          </thead>
          <tbody>
            {ids.map((id) => (
              <tr key={id}>
                <td className={styles.id}>{id}</td>
                <td>{classLabel(classNames, id)}</td>
                <td>
                  <input
                    type="checkbox"
                    aria-label={`${classLabel(classNames, id)} を平均から外す`}
                    checked={excluded.includes(id)}
                    onChange={(event) =>
                      onChange(
                        event.target.checked
                          ? [...excluded, id].sort((a, b) => a - b)
                          : excluded.filter((v) => v !== id),
                      )
                    }
                  />
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </>
  )
}
