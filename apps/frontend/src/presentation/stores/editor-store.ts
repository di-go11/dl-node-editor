import { createStore } from 'zustand/vanilla'
import type { StoreApi } from 'zustand/vanilla'

import type { EditorDocument, Position, Viewport } from '../../entity/document/document'
import type { RunState } from '../../application/run-state/run-state'
import { INITIAL_RUN_STATE } from '../../application/run-state/run-state'
import type { EditorContext } from '../../entity/editor-context/editor-context'
import { emptyEditorDocument } from '../../entity/document/document'
import type { GroupId } from '../../entity/document/node-group'
import {
  addToGroup,
  createGroup,
  dissolveGroups,
  groupOfNode,
  removeFromGroups,
  renameGroupMember,
  setGroupTitle,
} from '../../entity/document/node-group'
import { editorNodePositions } from '../../entity/document/node-position'
import type { ConnectionCheck } from '../../entity/graph-editing/connect'
import { connect, disconnectAll } from '../../entity/graph-editing/connect'
import { createNode } from '../../entity/graph-editing/create-node'
import { duplicateNodes } from '../../entity/graph-editing/duplicate'
import type { RenameResult } from '../../entity/graph-editing/rename'
import { checkNodeIdInput } from '../../entity/graph-editing/rename'
import type {
  ConnectionRef,
  EditorNodeId,
  SourceEndpoint,
  TargetEndpoint,
} from '../../entity/graph-editing/endpoint'
import { isGraphInputNode, isGraphOutputNode } from '../../entity/graph-editing/endpoint'
import {
  addNode,
  findNode,
  removeNode,
  replaceNodeSpec,
} from '../../entity/model-graph/model-graph'
import type { NodeId } from '../../entity/model-graph/node-id'
import type { ParamValues } from '../../entity/model-graph/node-spec'
import { withParams } from '../../entity/model-graph/node-spec'
import type { NodeCatalog } from '../../entity/node-catalog/catalog'
import type { TrainingSettings } from '../../entity/training/training-settings'
import {
  MODEL_NAME_PATTERN,
  defaultTrainingSettings,
} from '../../entity/training/training-settings'
import { findNodeType } from '../../entity/node-catalog/catalog'

import type { EditHistory } from './edit-history'
import { EMPTY_HISTORY, isEditChange, recordEdit, redoEdit, undoEdit } from './edit-history'

/**
 * エディタの状態(Zustand のストア)。
 *
 * ## 正本はドメインの EditorDocument
 *
 * React Flow の Node[] / Edge[] はここには持たない。描画のたびに
 * mappers/graph-to-flow.ts が document から導く(制御モード)。
 * ノードの並び順は重みの対応を決めるので(指示書 7.3)、並び順の正本を
 * ライブラリに渡さず、ドメインの関数だけが並びを変えられるようにしている。
 *
 * ## このストアは薄い
 *
 * 操作(アクション)は、エンティティ層の純粋関数(connect、createNode、removeNode …)を
 * 呼んで結果を入れ替えるだけにしている。規則はエンティティ層にあるので、
 * ストアを Redux や別のライブラリに替えても規則は書き直さずに済む。
 *
 * ## createStore で作り、Context で配る
 *
 * モジュールの最上位で 1 つだけ作るのではなく、createEditorStore で毎回作る。
 * テストごとに新しいストアを作れる(テスト同士が状態を共有しない)ことと、
 * カタログを外から渡せる(依存性注入)ことのためである。
 * React からは presentation/app の Context 経由で使う。
 */

/** 選択状態。保存しない(後から計算できず、モデルの意味でもない一時的な状態) */
export type EditorSelection = {
  readonly nodeIds: readonly EditorNodeId[]
  /** React Flow の Edge の ID(mappers/flow-ids.ts が作る) */
  readonly edgeIds: readonly string[]
  /** ノードのグループの ID(layout.groups の id) */
  readonly groupIds: readonly GroupId[]
}

export const EMPTY_SELECTION: EditorSelection = { nodeIds: [], edgeIds: [], groupIds: [] }

/** 複製したノードを、元のノードからどれだけずらして置くか(右下へ) */
export const DUPLICATE_OFFSET = 40

/**
 * ログの「操作の結果」の 1 行(保存しました、読み込めませんでした …)。
 *
 * 検証の Issue とは別の型にしている。Issue は「今のグラフの問題」で、グラフが変われば
 * 計算し直されて消える。こちらは「過去に起きた出来事」で、利用者が消すまで残る。
 */
export type LogMessage = {
  readonly id: number
  readonly level: 'info' | 'warning' | 'error'
  readonly text: string
}

/** 残しておく操作の結果の最大件数(古いものから捨てる) */
export const MAX_LOG_MESSAGES = 100

/**
 * 最後に保存した(または読み込んだ)時点の、文書の中身への参照。
 *
 * 文書はイミュータブルに更新している(変更のたびに新しいオブジェクトを作る)ので、
 * 「保存した時点のオブジェクトと今のオブジェクトが同じか」を比べるだけで、
 * 中身を深く比べなくても変更の有無が分かる。
 *
 * 表示範囲(viewport)は比べない。画面をスクロールしただけで「未保存」になると、
 * 確認のダイアログが頻繁に出て、本当に大事な警告が無視されるようになるためである。
 */
export type SavedSnapshot = {
  readonly name: string
  readonly context: EditorDocument['context']
  readonly graph: EditorDocument['graph']
  readonly positions: EditorDocument['layout']['positions']
  readonly groups: EditorDocument['layout']['groups']
  readonly training: EditorDocument['training']
}

export function snapshotOf(document: EditorDocument): SavedSnapshot {
  return {
    name: document.meta.name,
    context: document.context,
    graph: document.graph,
    positions: document.layout.positions,
    groups: document.layout.groups,
    training: document.training,
  }
}

/** 保存していない変更があるか */
export function isDocumentDirty(state: Pick<EditorState, 'document' | 'savedSnapshot'>): boolean {
  const current = snapshotOf(state.document)
  const saved = state.savedSnapshot
  return (
    current.name !== saved.name ||
    current.context !== saved.context ||
    current.graph !== saved.graph ||
    current.positions !== saved.positions ||
    current.groups !== saved.groups ||
    current.training !== saved.training
  )
}

export type EditorState = {
  readonly catalog: NodeCatalog
  readonly document: EditorDocument
  readonly selection: EditorSelection
  readonly savedSnapshot: SavedSnapshot
  /**
   * 文書を丸ごと入れ替えた回数。キャンバスの key に使い、読み込んだら作り直させる
   * (表示範囲を、読み込んだ文書の値で開き直すため)。
   */
  readonly documentRevision: number
  readonly messages: readonly LogMessage[]
  /** 学習の実行までの状態機械(application/run-state)。遷移の規則はそちらにある */
  readonly runState: RunState
  /**
   * 「このノードを画面の中央に表示して」という要求(ログのクリック)。
   * キャンバスが処理したら clearFocusRequest で消す。学習設定画面からエディタに移った直後の
   * ように、キャンバスがまだない時点で出された要求も、ここに残しておけば後で処理できる。
   */
  readonly focusRequest: { readonly nodeId: EditorNodeId } | null
  /** 取り消し・やり直しの履歴(edit-history.ts)。保存しない */
  readonly history: EditHistory
}

/**
 * 同じパラメータへの続けての入力を、取り消しの 1 回ぶんにまとめる時間(ミリ秒)。
 * パラメータの欄は 1 文字ごとに値を書き込むので、まとめないと '128' を戻すのに 3 回かかる。
 */
export const PARAM_EDIT_MERGE_MS = 1000

/**
 * 操作の型は、メソッド構文ではなく関数型のプロパティで書く。
 * `const addNode = useEditorStore((s) => s.addNode)` のように取り出して単独で呼ぶので、
 * this に依存しないことを型で表しておく(ESLint の unbound-method が検査する)。
 */
export type EditorActions = {
  /**
   * サイドバーからドロップしたノードを置く。置いたノードを選択状態にする。
   * 知らない種類・エディタ専用の種類なら何もせず null を返す。
   */
  readonly addNode: (typeId: string, position: Position) => NodeId | null
  readonly moveNode: (id: EditorNodeId, position: Position) => void
  /** 複数のノードをまとめて動かす(グループの枠のドラッグ)。1 回の状態更新で済ませる */
  readonly moveNodes: (
    moves: readonly { readonly id: EditorNodeId; readonly position: Position }[],
  ) => void
  /** ノードを消す(Input / Output は消せないので無視する) */
  readonly removeNodes: (ids: readonly EditorNodeId[]) => void
  /** つなぐ。規則に反すればグラフを変えず、理由を返す */
  readonly connect: (source: SourceEndpoint, target: TargetEndpoint) => ConnectionCheck
  readonly disconnect: (refs: readonly ConnectionRef[]) => void
  /**
   * ノードと線をまとめて消す(Delete キー)。
   *
   * React Flow はノードを消すとき、つながっている線の削除も同時に知らせてくる。
   * 線は ModelGraph の中の位置(ConnectionRef)で指しているので、先にノードを消すと
   * 位置がずれて別の線を外してしまう。1 つの操作の中で「線 → ノード」の順に処理し、
   * 両方を同じ時点の状態から計算する。
   */
  readonly deleteElements: (
    nodeIds: readonly EditorNodeId[],
    connections: readonly ConnectionRef[],
    /** 消すグループ。枠だけを消し、中のノードは残す(ノードも消すなら nodeIds に入れる) */
    groupIds?: readonly GroupId[],
  ) => void
  /**
   * 選んでいるノードとグループ(のメンバー)を、新しいグループにまとめる(Ctrl+G)。
   * 作ったグループを選択状態にして、その ID を返す。ノードを選んでいなければ null。
   */
  readonly groupSelection: () => GroupId | null
  /**
   * 選んでいるグループを解き、選んでいるノードをグループから外す(Ctrl+Shift+G)。
   * ノードそのものは消さない。
   */
  readonly ungroupSelection: () => void
  /** ノードを既存のグループに入れる(ほかのグループに入っていたら移す) */
  readonly addNodesToGroup: (groupId: GroupId, ids: readonly EditorNodeId[]) => void
  /** ノードをグループから外す */
  readonly removeNodesFromGroups: (ids: readonly EditorNodeId[]) => void
  readonly setGroupTitle: (groupId: GroupId, title: string) => void
  /**
   * 選んでいるノードを複製する(Ctrl+D)。選んでいるグループは、メンバーごと複製して
   * 新しいグループにする。複製は元の少し右下に置き、複製だけを選択状態にする。
   * 複製したノードの数を返す(Input / Output は複製できないので数えない)。
   */
  readonly duplicateSelection: () => number
  readonly updateParams: (id: NodeId, patch: ParamValues) => void
  /**
   * ノードの ID を付け替える(入力は検証前の文字列)。使えない ID なら状態を変えずに理由を返す。
   * 接続・出力・座標・選択状態の ID もまとめて書き換える。
   */
  readonly renameNode: (from: NodeId, input: string) => RenameResult
  readonly setSelection: (selection: EditorSelection) => void
  /** ヘッダのデータ形式・特徴抽出手法を切り替える。置いたノードは消さない(指示書 4.3) */
  readonly setContext: (context: EditorContext) => void
  readonly setViewport: (viewport: Viewport) => void
  /** 文書を丸ごと入れ替える(読み込み・新規作成)。入れ替えた直後は「保存済み」とみなす */
  readonly replaceDocument: (document: EditorDocument) => void
  /** 文書の名前(保存ファイルの meta.name とファイル名に使う) */
  readonly setDocumentName: (name: string) => void
  /**
   * 保存できたことを記録する(保存日時を入れ、未保存の印を消す)。
   *
   * 「保存した文書」を引数で受け取る。保存は非同期なので、保存の途中に利用者が
   * 編集を続けることがありうる。今の文書を保存済みとみなすと、その編集が
   * 保存されていないのに「未保存」の印が消えてしまう。
   */
  readonly markSaved: (savedDocument: EditorDocument, savedAt: string) => void
  readonly addMessages: (messages: readonly Omit<LogMessage, 'id'>[]) => void
  readonly clearMessages: () => void
  /** 学習設定がまだなければ、既定値で作る(学習設定画面を開いたとき) */
  readonly ensureTrainingSettings: () => void
  /** 学習設定を書き換える。学習設定がまだなければ何もしない */
  readonly updateTraining: (update: (settings: TrainingSettings) => TrainingSettings) => void
  readonly setRunState: (runState: RunState) => void
  /** ノードを選択し、画面の中央に表示するよう要求する */
  readonly focusNode: (id: EditorNodeId) => void
  readonly clearFocusRequest: () => void
  /** 編集を 1 つ取り消す(Ctrl+Z)。取り消せるものがなければ false */
  readonly undo: () => boolean
  /** 取り消した編集を 1 つやり直す(Ctrl+Shift+Z / Ctrl+Y)。やり直せるものがなければ false */
  readonly redo: () => boolean
  /**
   * ここから endHistoryBatch までの編集を、取り消しの 1 回ぶんにまとめる
   * (ノードのドラッグ。動かしている間、位置は何十回も書き込まれる)。
   */
  readonly beginHistoryBatch: () => void
  readonly endHistoryBatch: () => void
}

export type EditorStoreState = EditorState & EditorActions

export type EditorStore = StoreApi<EditorStoreState>

export type EditorStoreOptions = {
  readonly catalog: NodeCatalog
  readonly initialDocument?: EditorDocument
  /** 今の時刻(ミリ秒)。パラメータの入力をまとめる判定に使う。テストで差し替える */
  readonly now?: () => number
}

type StatePatch = Partial<EditorState>

export function createEditorStore(options: EditorStoreOptions): EditorStore {
  return createStore<EditorStoreState>()((rawSet, get) => {
    const now = options.now ?? (() => Date.now())

    /** 開いている「まとめ」(beginHistoryBatch)。recorded は、もう履歴に 1 つ積んだか */
    let batch: { depth: number; recorded: boolean } | null = null
    /** 直前に記録した編集の「まとめる鍵」(パラメータの入力)と、その時刻 */
    let lastMerge: { readonly key: string; readonly at: number } | null = null

    /**
     * 状態を書き換える。取り消しの対象(graph / 座標 / グループ)が変わるときは、
     * 変わる前の状態を履歴に積む。
     *
     * 各操作で履歴を積み忘れないよう、操作ごとには書かず、ここで一か所にまとめている。
     * 履歴に積まずに書き換えるとき(取り消しそのもの、文書の入れ替え)は rawSet を使う。
     */
    const set = (
      patch: StatePatch | ((state: EditorStoreState) => StatePatch),
      mergeKey?: string,
    ): void => {
      const state = get()
      const next = typeof patch === 'function' ? patch(state) : patch
      if (next.document === undefined || !isEditChange(state.document, next.document)) {
        rawSet(next)
        return
      }
      const at = now()
      const merged =
        (batch?.recorded ?? false) ||
        (mergeKey !== undefined &&
          lastMerge?.key === mergeKey &&
          at - lastMerge.at < PARAM_EDIT_MERGE_MS)
      lastMerge = mergeKey === undefined ? null : { key: mergeKey, at }
      if (batch !== null) batch.recorded = true
      rawSet({
        ...next,
        // まとめる場合も、やり直しの履歴は捨てる(新しい編集で枝分かれするため)
        history: merged
          ? { ...state.history, future: [] }
          : recordEdit(state.history, state.document),
      })
    }

    /** fn の中の編集を、取り消しの 1 回ぶんにまとめる(入れ子にしてよい) */
    const inBatch = (fn: () => void): void => {
      batch = batch === null ? { depth: 1, recorded: false } : { ...batch, depth: batch.depth + 1 }
      try {
        fn()
      } finally {
        endBatch()
      }
    }
    const endBatch = (): void => {
      if (batch === null) return
      batch = batch.depth <= 1 ? null : { ...batch, depth: batch.depth - 1 }
    }

    /** 取り消し・やり直しのあと、もうないノードやグループを選択から外す */
    const selectionWithin = (
      document: EditorDocument,
      selection: EditorSelection,
    ): EditorSelection => {
      const existing = new Set<string>(document.graph.nodes.map((node) => node.id))
      return {
        nodeIds: selection.nodeIds.filter(
          (id) => isGraphInputNode(id) || isGraphOutputNode(id) || existing.has(id),
        ),
        // 線の ID は端点の組から作るので、グラフが戻れば別の線を指しうる。選択を外しておく
        edgeIds: [],
        groupIds: selection.groupIds.filter((id) =>
          document.layout.groups.some((group) => group.id === id),
        ),
      }
    }

    /** 枠を消し、線を外し、ノードを消す(deleteElements の中身) */
    const deleteElementsNow = (
      nodeIds: readonly EditorNodeId[],
      connections: readonly ConnectionRef[],
      groupIds: readonly GroupId[],
    ): void => {
      if (groupIds.length > 0) {
        const { document, selection } = get()
        set({
          document: {
            ...document,
            layout: {
              ...document.layout,
              groups: dissolveGroups(document.layout.groups, groupIds),
            },
          },
          selection: {
            ...selection,
            groupIds: selection.groupIds.filter((id) => !groupIds.includes(id)),
          },
        })
      }
      get().disconnect(connections)
      get().removeNodes(nodeIds)
    }

    /** document の一部だけを書き換える */
    const updateDocument = (
      update: (document: EditorDocument) => EditorDocument,
      mergeKey?: string,
    ): void => {
      set((state) => ({ document: update(state.document) }), mergeKey)
    }

    const initialDocument = options.initialDocument ?? emptyEditorDocument()
    let nextMessageId = 1

    return {
      catalog: options.catalog,
      document: initialDocument,
      selection: EMPTY_SELECTION,
      savedSnapshot: snapshotOf(initialDocument),
      documentRevision: 0,
      messages: [],
      runState: INITIAL_RUN_STATE,
      focusRequest: null,
      history: EMPTY_HISTORY,

      addNode: (typeId, position) => {
        const { catalog, document } = get()
        const def = findNodeType(catalog, typeId)
        if (def === undefined || def.editorOnly) return null

        const node = createNode(def, document.graph)
        const positions = new Map(document.layout.positions).set(node.id, position)
        set({
          document: {
            ...document,
            graph: addNode(document.graph, node),
            layout: { ...document.layout, positions },
          },
          selection: { nodeIds: [node.id], edgeIds: [], groupIds: [] },
        })
        return node.id
      },

      moveNodes: (moves) => {
        if (moves.length === 0) return
        updateDocument((document) => {
          const positions = new Map(document.layout.positions)
          for (const { id, position } of moves) positions.set(id, position)
          return { ...document, layout: { ...document.layout, positions } }
        })
      },

      moveNode: (id, position) => {
        updateDocument((document) => ({
          ...document,
          layout: {
            ...document.layout,
            positions: new Map(document.layout.positions).set(id, position),
          },
        }))
      },

      removeNodes: (ids) => {
        const removable = ids.filter(
          (id): id is NodeId => !isGraphInputNode(id) && !isGraphOutputNode(id),
        )
        if (removable.length === 0) return

        const { document, selection } = get()
        const positions = new Map(document.layout.positions)
        let graph = document.graph
        for (const id of removable) {
          graph = removeNode(graph, id)
          positions.delete(id)
        }
        // 消したノードはグループからも外す。メンバーのいなくなったグループは消える
        const groups = removeFromGroups(document.layout.groups, removable)
        set({
          document: { ...document, graph, layout: { ...document.layout, positions, groups } },
          // 消したノードと、それにつながっていた線(と消えたグループ)は選択から外す
          selection: {
            nodeIds: selection.nodeIds.filter((id) => !removable.includes(id as NodeId)),
            edgeIds: [],
            groupIds: selection.groupIds.filter((id) => groups.some((group) => group.id === id)),
          },
        })
      },

      connect: (source, target) => {
        const { catalog, document } = get()
        const result = connect(document.graph, catalog, source, target)
        if (!result.ok) return result
        set({ document: { ...document, graph: result.graph } })
        return { ok: true }
      },

      disconnect: (refs) => {
        if (refs.length === 0) return
        const { document, selection } = get()
        set({
          document: { ...document, graph: disconnectAll(document.graph, refs) },
          selection: { ...selection, edgeIds: [] },
        })
      },

      deleteElements: (nodeIds, connections, groupIds = []) => {
        // 枠・線・ノードを別々に書き換えるが、Delete の 1 回は取り消しの 1 回にする
        inBatch(() => {
          deleteElementsNow(nodeIds, connections, groupIds)
        })
      },

      undo: () => {
        const { history, document, selection } = get()
        const result = undoEdit(history, document)
        if (result === null) return false
        batch = null
        lastMerge = null
        rawSet({
          document: result.document,
          history: result.history,
          selection: selectionWithin(result.document, selection),
        })
        return true
      },

      redo: () => {
        const { history, document, selection } = get()
        const result = redoEdit(history, document)
        if (result === null) return false
        batch = null
        lastMerge = null
        rawSet({
          document: result.document,
          history: result.history,
          selection: selectionWithin(result.document, selection),
        })
        return true
      },

      beginHistoryBatch: () => {
        // ドラッグの終わりを取りこぼしても、次のドラッグで作り直す(入れ子にしない)
        batch = { depth: 1, recorded: false }
      },

      endHistoryBatch: () => {
        batch = null
      },

      groupSelection: () => {
        const { document, selection } = get()
        const { groups } = document.layout
        // 選んだグループのメンバーも含める。グループどうしを選べば 1 つにまとまる
        const members = [
          ...groups
            .filter((group) => selection.groupIds.includes(group.id))
            .flatMap((group) => group.nodeIds),
          ...selection.nodeIds,
        ]
        const created = createGroup(groups, members)
        if (created.id === null) return null
        set({
          document: { ...document, layout: { ...document.layout, groups: created.groups } },
          selection: { nodeIds: [], edgeIds: [], groupIds: [created.id] },
        })
        return created.id
      },

      ungroupSelection: () => {
        const { document, selection } = get()
        if (selection.groupIds.length === 0 && selection.nodeIds.length === 0) return
        const groups = removeFromGroups(
          dissolveGroups(document.layout.groups, selection.groupIds),
          selection.nodeIds,
        )
        if (groups === document.layout.groups) return
        set({
          document: { ...document, layout: { ...document.layout, groups } },
          selection: {
            ...selection,
            groupIds: selection.groupIds.filter((id) => groups.some((group) => group.id === id)),
          },
        })
      },

      addNodesToGroup: (groupId, ids) => {
        updateDocument((document) => {
          const groups = addToGroup(document.layout.groups, groupId, ids)
          return groups === document.layout.groups
            ? document
            : { ...document, layout: { ...document.layout, groups } }
        })
      },

      removeNodesFromGroups: (ids) => {
        updateDocument((document) => {
          if (!ids.some((id) => groupOfNode(document.layout.groups, id) !== undefined)) {
            return document
          }
          const groups = removeFromGroups(document.layout.groups, ids)
          return { ...document, layout: { ...document.layout, groups } }
        })
      },

      setGroupTitle: (groupId, title) => {
        updateDocument((document) => ({
          ...document,
          layout: {
            ...document.layout,
            groups: setGroupTitle(document.layout.groups, groupId, title),
          },
        }))
      },

      duplicateSelection: () => {
        const { document, selection } = get()
        const { groups } = document.layout
        const selectedGroups = groups.filter((group) => selection.groupIds.includes(group.id))
        const targets = new Set<string>([
          ...selection.nodeIds,
          ...selectedGroups.flatMap((group) => group.nodeIds),
        ])
        const modelIds = [...targets].filter(
          (id): id is NodeId => !isGraphInputNode(id) && !isGraphOutputNode(id),
        )
        const { graph, idMap } = duplicateNodes(document.graph, modelIds)
        if (idMap.size === 0) return 0

        // 複製は元のノードの右下に置く。元に座標が保存されていなければ、描画と同じ仮の位置から
        const current = editorNodePositions(document)
        const positions = new Map(document.layout.positions)
        for (const [from, to] of idMap) {
          const origin = current.get(from) ?? { x: 0, y: 0 }
          positions.set(to, { x: origin.x + DUPLICATE_OFFSET, y: origin.y + DUPLICATE_OFFSET })
        }

        // 選んだグループは、複製したメンバーで新しいグループにする(題名も写す)
        let nextGroups = groups
        const copiedGroupIds: GroupId[] = []
        for (const group of selectedGroups) {
          const copies = group.nodeIds.flatMap((id) => {
            const copy = idMap.get(id as NodeId)
            return copy === undefined ? [] : [copy]
          })
          const created = createGroup(nextGroups, copies, group.title)
          nextGroups = created.groups
          if (created.id !== null) copiedGroupIds.push(created.id)
        }
        // グループごとではなくノードだけを複製したなら、複製は元のノードと同じグループに入れる
        for (const [from, to] of idMap) {
          if (selectedGroups.some((group) => group.nodeIds.includes(from))) continue
          const group = groupOfNode(groups, from)
          if (group !== undefined) nextGroups = addToGroup(nextGroups, group.id, [to])
        }

        set({
          document: {
            ...document,
            graph,
            layout: { ...document.layout, positions, groups: nextGroups },
          },
          selection: { nodeIds: [...idMap.values()], edgeIds: [], groupIds: copiedGroupIds },
        })
        return idMap.size
      },

      updateParams: (id, patch) => {
        updateDocument(
          (document) => {
            const node = findNode(document.graph, id)
            if (node === undefined) return document
            return {
              ...document,
              graph: replaceNodeSpec(document.graph, id, withParams(node.spec, patch)),
            }
          },
          // 同じノードの同じパラメータへの続けての入力は、取り消しの 1 回ぶんにまとめる
          `params:${id}:${Object.keys(patch).sort().join(',')}`,
        )
      },

      renameNode: (from, input) => {
        const { document, selection } = get()
        const result = checkNodeIdInput(document.graph, from, input)
        if (!result.ok || result.id === from) return result

        const to = result.id
        // 座標の表は挿入順を保ったまま、キーだけを差し替える(保存ファイルの差分を小さくするため)
        const positions = new Map(
          [...document.layout.positions].map(([id, position]) => [id === from ? to : id, position]),
        )
        const groups = renameGroupMember(document.layout.groups, from, to)
        set({
          document: {
            ...document,
            graph: result.graph,
            layout: { ...document.layout, positions, groups },
          },
          selection: {
            ...selection,
            nodeIds: selection.nodeIds.map((id) => (id === from ? to : id)),
          },
        })
        return result
      },

      setSelection: (selection) => {
        set({ selection })
      },

      setContext: (context) => {
        updateDocument((document) => ({ ...document, context }))
      },

      setViewport: (viewport) => {
        updateDocument((document) => ({ ...document, layout: { ...document.layout, viewport } }))
      },

      replaceDocument: (document) => {
        // 別の文書に入れ替えたら、前の文書の取り消し履歴は使えない
        batch = null
        lastMerge = null
        rawSet((state) => ({
          document,
          selection: EMPTY_SELECTION,
          savedSnapshot: snapshotOf(document),
          documentRevision: state.documentRevision + 1,
          // 別の文書のチェック結果を持ち越さない(学習中なら、その状態は残す)
          runState: state.runState.kind === 'running' ? state.runState : INITIAL_RUN_STATE,
          focusRequest: null,
          history: EMPTY_HISTORY,
        }))
      },

      setDocumentName: (name) => {
        updateDocument((document) => ({ ...document, meta: { ...document.meta, name } }))
      },

      markSaved: (savedDocument, savedAt) => {
        const { document } = get()
        set({
          document: { ...document, meta: { ...document.meta, savedAt } },
          savedSnapshot: snapshotOf(savedDocument),
        })
      },

      addMessages: (messages) => {
        if (messages.length === 0) return
        const added = messages.map((message) => ({ ...message, id: nextMessageId++ }))
        set((state) => ({ messages: [...state.messages, ...added].slice(-MAX_LOG_MESSAGES) }))
      },

      clearMessages: () => {
        set({ messages: [] })
      },

      ensureTrainingSettings: () => {
        updateDocument((document) => {
          if (document.training !== null) return document
          // モデル名は文書の名前から取る。checkpoint のファイル名に使えない文字を含むなら既定値のまま
          const defaults = defaultTrainingSettings()
          const name = document.meta.name
          const modelName = MODEL_NAME_PATTERN.test(name) ? name : defaults.modelName
          return { ...document, training: { ...defaults, modelName } }
        })
      },

      updateTraining: (update) => {
        updateDocument((document) =>
          document.training === null
            ? document
            : { ...document, training: update(document.training) },
        )
      },

      setRunState: (runState) => {
        set({ runState })
      },

      focusNode: (id) => {
        set({
          selection: { nodeIds: [id], edgeIds: [], groupIds: [] },
          focusRequest: { nodeId: id },
        })
      },

      clearFocusRequest: () => {
        set({ focusRequest: null })
      },
    }
  })
}

/*
 * 開発サーバー(Vite)で、このファイルを書き換えたときはページを丸ごと読み込み直す。
 *
 * ストアは EditorSession の state に入っている。React のホットリロード(Fast Refresh)は
 * state を保つので、このファイルだけを差し替えると、画面は新しいコードなのにストアは
 * 古い createEditorStore で作ったもの(新しい操作を持たない)のまま動き続ける。
 * 例えば操作を足したあと、その操作を呼ぶキーを押すと「関数がない」という例外になる。
 * 読み込み直せば、組み立て途中のグラフは消える(開発時だけの話なので、食い違うよりよい)。
 */
if (import.meta.hot) {
  // 差し替えをこのファイルで受け止め(Fast Refresh まで伝えない)、ページを読み込み直す
  import.meta.hot.accept(() => {
    window.location.reload()
  })
}
