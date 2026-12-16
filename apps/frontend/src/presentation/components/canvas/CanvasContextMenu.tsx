import { useEffect, useRef } from 'react'
import type { KeyboardEvent } from 'react'

import styles from './Canvas.module.css'

export type ContextMenuItem = {
  readonly label: string
  /** 同じ操作のキー(表示するだけ) */
  readonly shortcut: string
  readonly disabled: boolean
  readonly onSelect: () => void
}

export type CanvasContextMenuProps = {
  /** キャンバスの左上からの位置(ピクセル) */
  readonly x: number
  readonly y: number
  readonly items: readonly ContextMenuItem[]
  readonly onClose: () => void
}

/**
 * キャンバスの右クリックで出すメニュー(グループ化・複製・削除など)。
 *
 * 項目を選ぶ、メニューの外を押す、Esc を押す、のどれかで閉じる。
 * 開いたら先頭の項目にフォーカスを移し、↑↓ で項目を移れるようにする(キーボードだけでも使える)。
 */
export function CanvasContextMenu({ x, y, items, onClose }: CanvasContextMenuProps) {
  const menuRef = useRef<HTMLDivElement>(null)

  useEffect(() => {
    const enabled = menuRef.current?.querySelector<HTMLButtonElement>('button:not(:disabled)')
    enabled?.focus()
  }, [])

  useEffect(() => {
    // メニューの外を押したら閉じる。右クリックで別の場所に開き直すときも、まずここで閉じる
    const onPointerDown = (event: PointerEvent): void => {
      if (!(event.target instanceof Node) || !menuRef.current?.contains(event.target)) onClose()
    }
    window.addEventListener('pointerdown', onPointerDown, true)
    return () => window.removeEventListener('pointerdown', onPointerDown, true)
  }, [onClose])

  const onKeyDown = (event: KeyboardEvent<HTMLDivElement>): void => {
    if (event.key === 'Escape') {
      event.preventDefault()
      onClose()
      return
    }
    if (event.key !== 'ArrowDown' && event.key !== 'ArrowUp') return
    event.preventDefault()
    const buttons = [
      ...(menuRef.current?.querySelectorAll<HTMLButtonElement>('button:not(:disabled)') ?? []),
    ]
    if (buttons.length === 0) return
    const index = buttons.findIndex((button) => button === document.activeElement)
    const step = event.key === 'ArrowDown' ? 1 : -1
    buttons[(index + step + buttons.length) % buttons.length]?.focus()
  }

  return (
    <div
      ref={menuRef}
      className={styles.contextMenu}
      style={{ left: x, top: y }}
      role="menu"
      aria-label="編集メニュー"
      onKeyDown={onKeyDown}
      // メニューの上での右クリックで、ブラウザのメニューを出さない
      onContextMenu={(event) => event.preventDefault()}
    >
      {items.map((item) => (
        <button
          key={item.label}
          type="button"
          role="menuitem"
          className={styles.contextMenuItem}
          disabled={item.disabled}
          onClick={() => {
            onClose()
            item.onSelect()
          }}
        >
          <span>{item.label}</span>
          <span className={styles.contextMenuShortcut}>{item.shortcut}</span>
        </button>
      ))}
    </div>
  )
}
