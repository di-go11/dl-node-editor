import type { ReactNode } from 'react'
import { useId, useState } from 'react'

import styles from './CollapsibleSection.module.css'

/**
 * 見出しのボタンで中身を開閉できる節(学習の記録の画面・進捗画面の各セクション)。
 * 閉じても中身は消さずに隠す(選んだノードなど、中の状態を残すため)。
 */
export function CollapsibleSection({
  title,
  label,
  defaultOpen = true,
  actions,
  children,
}: {
  /** 見出し(ボタンの名前にもなる) */
  readonly title: ReactNode
  /** 節の名前(読み上げ・テストで使う)。title が文字列なら省略できる */
  readonly label?: string
  readonly defaultOpen?: boolean
  /** 見出しの右に置く操作(CSV で保存など)。閉じていても出す */
  readonly actions?: ReactNode
  readonly children: ReactNode
}) {
  const [open, setOpen] = useState(defaultOpen)
  const bodyId = useId()
  const name = label ?? (typeof title === 'string' ? title : undefined)
  return (
    <section aria-label={name} className={styles.section}>
      <div className={styles.header}>
        <h2 className={styles.heading}>
          <button
            type="button"
            className={styles.toggle}
            aria-expanded={open}
            aria-controls={bodyId}
            onClick={() => setOpen((value) => !value)}
          >
            <span className={styles.chevron} aria-hidden="true">
              {open ? '▾' : '▸'}
            </span>
            {title}
          </button>
        </h2>
        {actions}
      </div>
      <div id={bodyId} hidden={!open}>
        {children}
      </div>
    </section>
  )
}
