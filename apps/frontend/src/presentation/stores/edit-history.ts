import type { EditorDocument } from '../../entity/document/document'

/**
 * 編集の取り消し(Ctrl+Z)とやり直し(Ctrl+Shift+Z / Ctrl+Y)のための履歴。
 *
 * ## 何を取り消せるか
 *
 * キャンバスでの編集、つまり graph(ノード・接続・パラメータ)と、ノードの座標・グループだけを記録する。
 *
 *   記録する     … ノードの追加・削除・移動・複製、接続、パラメータ、ID の変更、グループの操作
 *   記録しない   … 表示範囲(スクロールやズーム)、選択、学習設定、データ形式などの条件、文書の名前
 *
 * 表示範囲を記録すると、画面を動かしただけで取り消しの 1 回ぶんを使ってしまう。
 * 学習設定と条件は別の画面やヘッダで変えるもので、キャンバスで Ctrl+Z を押したときに
 * 戻ると驚かせる(入力欄の中の Ctrl+Z は、ブラウザの文字の取り消しのまま)。
 *
 * ## 文書を丸ごとではなく、3 つの参照だけを持つ
 *
 * 文書はイミュータブルに更新しているので、変更前の graph / positions / groups の参照を
 * 取っておくだけで、その時点に戻せる(中身を写さないので軽い)。取り消しで戻した参照は
 * 保存した時点の参照と同じになりうるので、保存した状態まで戻せば「未保存」の印も消える。
 */

export type EditSnapshot = {
  readonly graph: EditorDocument['graph']
  readonly positions: EditorDocument['layout']['positions']
  readonly groups: EditorDocument['layout']['groups']
}

export type EditHistory = {
  /** 古い順。最後が直前の状態 */
  readonly past: readonly EditSnapshot[]
  /** 取り消した状態。最後が、次にやり直す状態 */
  readonly future: readonly EditSnapshot[]
}

export const EMPTY_HISTORY: EditHistory = { past: [], future: [] }

/** 取り消せる回数の上限(古いものから捨てる) */
export const MAX_HISTORY = 100

export function editSnapshotOf(document: EditorDocument): EditSnapshot {
  return {
    graph: document.graph,
    positions: document.layout.positions,
    groups: document.layout.groups,
  }
}

/** 取り消しの対象になる部分が変わったか */
export function isEditChange(before: EditorDocument, after: EditorDocument): boolean {
  return (
    before.graph !== after.graph ||
    before.layout.positions !== after.layout.positions ||
    before.layout.groups !== after.layout.groups
  )
}

/** 文書の編集部分だけを、記録した時点に戻す(表示範囲・学習設定などは今のまま) */
export function applyEditSnapshot(
  document: EditorDocument,
  snapshot: EditSnapshot,
): EditorDocument {
  return {
    ...document,
    graph: snapshot.graph,
    layout: { ...document.layout, positions: snapshot.positions, groups: snapshot.groups },
  }
}

/** 変更の前の状態を記録する。やり直しの履歴は捨てる(新しい編集で枝分かれするため) */
export function recordEdit(history: EditHistory, before: EditorDocument): EditHistory {
  return { past: [...history.past, editSnapshotOf(before)].slice(-MAX_HISTORY), future: [] }
}

/** 1 つ取り消す。取り消せなければ null */
export function undoEdit(
  history: EditHistory,
  current: EditorDocument,
): { readonly history: EditHistory; readonly document: EditorDocument } | null {
  const previous = history.past.at(-1)
  if (previous === undefined) return null
  return {
    document: applyEditSnapshot(current, previous),
    history: {
      past: history.past.slice(0, -1),
      future: [...history.future, editSnapshotOf(current)],
    },
  }
}

/** 1 つやり直す。やり直せなければ null */
export function redoEdit(
  history: EditHistory,
  current: EditorDocument,
): { readonly history: EditHistory; readonly document: EditorDocument } | null {
  const next = history.future.at(-1)
  if (next === undefined) return null
  return {
    document: applyEditSnapshot(current, next),
    history: {
      past: [...history.past, editSnapshotOf(current)],
      future: history.future.slice(0, -1),
    },
  }
}
