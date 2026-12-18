import { describe, expect, it } from 'vitest'

import { isTextEntryTarget, shortcutOf } from './use-editing-shortcuts'

const key = (
  k: string,
  modifiers: Partial<Record<'ctrlKey' | 'metaKey' | 'shiftKey' | 'altKey', boolean>> = {},
) => ({ key: k, ctrlKey: false, metaKey: false, shiftKey: false, altKey: false, ...modifiers })

describe('shortcutOf', () => {
  it('Ctrl+D は複製、Ctrl+G はグループ化、Ctrl+Shift+G はグループ解除', () => {
    expect(shortcutOf(key('d', { ctrlKey: true }))).toBe('duplicate')
    expect(shortcutOf(key('g', { ctrlKey: true }))).toBe('group')
    // Shift を押すと key は大文字になる
    expect(shortcutOf(key('G', { ctrlKey: true, shiftKey: true }))).toBe('ungroup')
  })

  it('Mac の Cmd でもよい', () => {
    expect(shortcutOf(key('d', { metaKey: true }))).toBe('duplicate')
  })

  it('Ctrl なし・Alt つき・ほかのキーは扱わない', () => {
    expect(shortcutOf(key('d'))).toBeNull()
    expect(shortcutOf(key('d', { ctrlKey: true, altKey: true }))).toBeNull()
    expect(shortcutOf(key('s', { ctrlKey: true }))).toBeNull()
  })
})

describe('isTextEntryTarget', () => {
  it('入力欄・テキストエリア・セレクトの上では横取りしない', () => {
    expect(isTextEntryTarget(document.createElement('input'))).toBe(true)
    expect(isTextEntryTarget(document.createElement('textarea'))).toBe(true)
    expect(isTextEntryTarget(document.createElement('select'))).toBe(true)
    expect(isTextEntryTarget(document.createElement('div'))).toBe(false)
    expect(isTextEntryTarget(null)).toBe(false)
  })
})

describe('shortcutOf - 取り消しとやり直し', () => {
  it('Ctrl+Z は取り消し、Ctrl+Shift+Z と Ctrl+Y はやり直し', () => {
    expect(shortcutOf(key('z', { ctrlKey: true }))).toBe('undo')
    expect(shortcutOf(key('Z', { ctrlKey: true, shiftKey: true }))).toBe('redo')
    expect(shortcutOf(key('y', { ctrlKey: true }))).toBe('redo')
    expect(shortcutOf(key('z', { metaKey: true }))).toBe('undo')
  })
})
