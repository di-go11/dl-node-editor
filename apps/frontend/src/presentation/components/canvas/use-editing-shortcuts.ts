import { useEffect } from 'react'

import type { EditorStore } from '../../stores/editor-store'

/**
 * キャンバスの編集のキー操作。
 *
 *   Ctrl+Z                 … 取り消す
 *   Ctrl+Shift+Z / Ctrl+Y  … やり直す
 *   Ctrl+D                 … 複製する
 *   Ctrl+G                 … グループにまとめる
 *   Ctrl+Shift+G           … グループを解く / グループから外す
 *
 * Delete キーは React Flow が受け持つ(deleteKeyCode)。React Flow にはこれらの
 * キー操作はないので、ここで window のキー入力を見る。Mac では Ctrl の代わりに Cmd でもよい。
 *
 * ブラウザの操作(ブックマーク、ページ内検索)と重なるものもあるので、preventDefault で止める。
 * 入力欄の中では横取りしない(Ctrl+Z は入力した文字の取り消しのまま)。
 */
export type EditingShortcut = 'undo' | 'redo' | 'duplicate' | 'group' | 'ungroup'

/** キー入力を、編集の操作に読み替える。対応しないキーなら null */
export function shortcutOf(
  event: Pick<KeyboardEvent, 'key' | 'ctrlKey' | 'metaKey' | 'shiftKey' | 'altKey'>,
): EditingShortcut | null {
  if (!(event.ctrlKey || event.metaKey) || event.altKey) return null
  const key = event.key.toLowerCase()
  if (key === 'z') return event.shiftKey ? 'redo' : 'undo'
  if (key === 'y' && !event.shiftKey) return 'redo'
  if (key === 'd' && !event.shiftKey) return 'duplicate'
  if (key === 'g') return event.shiftKey ? 'ungroup' : 'group'
  return null
}

/** 文字を入力している最中か(そのときはキー操作を横取りしない) */
export function isTextEntryTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false
  return (
    target.isContentEditable ||
    target instanceof HTMLInputElement ||
    target instanceof HTMLTextAreaElement ||
    target instanceof HTMLSelectElement
  )
}

export function runShortcut(store: EditorStore, shortcut: EditingShortcut): void {
  const state = store.getState()
  switch (shortcut) {
    case 'undo':
      state.undo()
      break
    case 'redo':
      state.redo()
      break
    case 'duplicate':
      state.duplicateSelection()
      break
    case 'group':
      state.groupSelection()
      break
    case 'ungroup':
      state.ungroupSelection()
      break
  }
}

export function useEditingShortcuts(store: EditorStore): void {
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent): void => {
      if (isTextEntryTarget(event.target)) return
      const shortcut = shortcutOf(event)
      if (shortcut === null) return
      event.preventDefault()
      runShortcut(store, shortcut)
    }
    window.addEventListener('keydown', onKeyDown)
    return () => window.removeEventListener('keydown', onKeyDown)
  }, [store])
}
