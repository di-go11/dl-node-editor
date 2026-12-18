import {
  Background,
  Controls,
  MiniMap,
  ReactFlow,
  useNodesInitialized,
  useReactFlow,
} from '@xyflow/react'
import type {
  Connection,
  Dimensions,
  Edge,
  EdgeChange,
  NodeChange,
  OnDelete,
  OnNodeDrag,
  SelectionDragHandler,
  Viewport,
} from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import type { DragEvent, MouseEvent as ReactMouseEvent } from 'react'

import type { GroupId } from '../../../entity/document/node-group'
import { groupOfNode } from '../../../entity/document/node-group'
import { editorNodePositions } from '../../../entity/document/node-position'
import { checkConnection } from '../../../entity/graph-editing/connect'
import type { ConnectionRef, EditorNodeId } from '../../../entity/graph-editing/endpoint'
import { isGraphInputNode, isGraphOutputNode } from '../../../entity/graph-editing/endpoint'
import type { Issue } from '../../../entity/validation/issue'
import {
  endpointsOfConnection,
  interpretEdgeChanges,
  interpretNodeChanges,
  toEditorNodeId,
  withMeasurements,
} from '../../mappers/flow-changes'
import { groupFlowId, parseGroupFlowId } from '../../mappers/flow-ids'
import { MODEL_NODE_TYPE, graphToFlow } from '../../mappers/graph-to-flow'
import type { CanvasFlowNode, ConnectionFlowEdge } from '../../mappers/graph-to-flow'
import {
  GROUP_NODE_TYPE,
  expandGroupMoves,
  groupsToFlow,
  membershipAfterDrag,
} from '../../mappers/group-to-flow'
import { useEditorStore, useEditorStoreApi } from '../../stores/editor-store-context'

import styles from './Canvas.module.css'
import { CanvasContextMenu } from './CanvasContextMenu'
import type { ContextMenuItem } from './CanvasContextMenu'
import { GroupNode } from './GroupNode'
import { ModelNode } from './ModelNode'
import { MULTI_SELECTION_KEYS } from './multi-select'
import { getDraggedNodeType, isNodeDrag } from './node-drag'
import { runShortcut, useEditingShortcuts } from './use-editing-shortcuts'

/**
 * ノードエディタのキャンバス(React Flow を **制御モード** で使う)。
 *
 *   ストア(正本) ──graphToFlow──▶ nodes / edges ──▶ <ReactFlow>
 *        ▲                                               │ 利用者の操作
 *        └──── ストアの操作 ◀── interpret*Changes ◀───────┘(変更の配列)
 *
 * React Flow は自分では状態を持たず、表示と「操作があった」という通知だけを受け持つ。
 * ノードの並び順・接続の規則・ID の採番は、すべてストア(とその先のエンティティ層)が決める。
 *
 * React Flow でしか分からない「ノードの測定済みの大きさ」だけは、この部品の中の
 * state に持つ(ドメインの情報ではないので、ストアには入れない)。
 *
 * ## グループの枠
 *
 * グループの枠も React Flow のノードとして、モデルのノードより奥に描く(mappers/group-to-flow.ts)。
 * 枠のドラッグはメンバーの移動に読み替え、ノードのドラッグを終えたときには
 * 枠への出入り(グループに入る・外れる)を決める。
 *
 * ## 操作
 *
 *   右クリック             … 編集メニュー(複製・グループ化・グループ解除・削除)
 *   Delete / Backspace     … 選んだノード・線・グループの枠を消す(枠を消しても中のノードは残る)
 *   Ctrl+Z                 … 取り消す(ドラッグ 1 回、Delete 1 回がそれぞれ 1 回ぶん)
 *   Ctrl+Shift+Z / Ctrl+Y  … やり直す
 *   Ctrl+D                 … 選んだノードを複製する
 *   Ctrl+G                 … 選んだノードをグループにまとめる
 *   Ctrl+Shift+G           … 選んだグループを解く / 選んだノードをグループから外す
 *   Shift+クリック          … ノードを選択に足す(複数選択)
 *   Alt+ドラッグ            … ノードを枠の外に出して、グループから外す
 */

// nodeTypes は描画のたびに作り直してはならない(React Flow が毎回全ノードを作り直す)。
// そのためコンポーネントの外に置く
const NODE_TYPES = { [MODEL_NODE_TYPE]: ModelNode, [GROUP_NODE_TYPE]: GroupNode }

const EDGE_COLORS: Readonly<Record<string, string>> = {
  feature: 'var(--port-feature)',
  tokens: 'var(--port-tokens)',
  indices: 'var(--port-indices)',
  any: 'var(--port-any)',
  unknown: 'var(--port-any)',
}

export type EditorCanvasProps = {
  /** 検証の結果(ノードに問題の数を出す)。EditorPage が計算してログと共有する */
  readonly issues: readonly Issue[]
}

export function EditorCanvas({ issues }: EditorCanvasProps) {
  const store = useEditorStoreApi()
  const document = useEditorStore((state) => state.document)
  const catalog = useEditorStore((state) => state.catalog)
  const selection = useEditorStore((state) => state.selection)
  const focusRequest = useEditorStore((state) => state.focusRequest)
  const { screenToFlowPosition, fitView, deleteElements } = useReactFlow()
  const canvasRef = useRef<HTMLDivElement>(null)
  /** 右クリックメニューの位置(キャンバスの左上から)。閉じていれば null */
  const [menu, setMenu] = useState<{ readonly x: number; readonly y: number } | null>(null)
  const nodesInitialized = useNodesInitialized()

  const [measured, setMeasured] = useState<ReadonlyMap<string, Dimensions>>(() => new Map())
  // 操作の通知を受けたときに、描画を待たずに今の大きさを読むための写し
  const measuredRef = useRef(measured)
  useEffect(() => {
    measuredRef.current = measured
  }, [measured])
  // 表示範囲の初期値は、開いた瞬間の文書から 1 度だけ決める。保存されていなければ全体が収まるようにする
  const [initialViewport] = useState(() => document.layout.viewport)

  const elements = useMemo(
    () => graphToFlow({ document, catalog, selection, issues }),
    [document, catalog, selection, issues],
  )
  const groupNodes = useMemo(
    () =>
      groupsToFlow({
        groups: document.layout.groups,
        positions: editorNodePositions(document),
        sizes: measured,
        selectedGroupIds: selection.groupIds,
      }),
    [document, measured, selection.groupIds],
  )
  const nodes = useMemo(
    // 枠を先に並べる(奥に描く。重なり順そのものは zIndex でも決めている)
    (): CanvasFlowNode[] => [...groupNodes, ...withMeasurements(elements.nodes, measured)],
    [groupNodes, elements.nodes, measured],
  )
  const edges = useMemo(
    () =>
      elements.edges.map((edge): ConnectionFlowEdge => ({
        ...edge,
        // 線の色を、流れるデータの種類(ポートの色)にそろえる。
        // 色を style で直接指定すると React Flow の「選択中」の見た目が上書きされるので、
        // 選んだ線はここで太く・選択色にする(選んだと分からないと、Delete で消せることにも気づけない)
        style: edge.selected
          ? { stroke: 'var(--color-selection)', strokeWidth: 4 }
          : { stroke: EDGE_COLORS[edge.data?.kind ?? 'unknown'], strokeWidth: 2 },
      })),
    [elements.edges],
  )

  /**
   * ログのクリックで出された「このノードを中央に表示して」という要求を処理する。
   *
   * ノードの大きさを測り終えるまでは、どこが中央か分からない(fitView が効かない)。
   * 学習設定画面から移ってきた直後はキャンバスを作ったばかりなので、
   * useNodesInitialized で測り終えるのを待ってから処理する。
   */
  useEffect(() => {
    if (focusRequest === null || !nodesInitialized) return
    void fitView({ nodes: [{ id: focusRequest.nodeId }], duration: 300, maxZoom: 1.2 })
    store.getState().clearFocusRequest()
  }, [focusRequest, nodesInitialized, fitView, store])

  const onNodesChange = useCallback(
    (changes: NodeChange<CanvasFlowNode>[]) => {
      const state = store.getState()
      const effects = interpretNodeChanges(changes, state.selection)
      // 枠の移動はメンバーの移動に読み替える。枠の位置は今の状態から計算し直す
      state.moveNodes(
        expandGroupMoves({
          nodeMoves: effects.moves,
          groupMoves: effects.groupMoves,
          groups: state.document.layout.groups,
          positions: editorNodePositions(state.document),
          sizes: measuredRef.current,
        }),
      )
      if (effects.selection !== null) state.setSelection(effects.selection)
      if (effects.measurements.length > 0) {
        setMeasured((previous) => {
          const next = new Map(previous)
          for (const { id, dimensions } of effects.measurements) next.set(id, dimensions)
          return next
        })
      }
    },
    [store],
  )

  const onEdgesChange = useCallback(
    (changes: EdgeChange<ConnectionFlowEdge>[]) => {
      const state = store.getState()
      const next = interpretEdgeChanges(changes, state.selection)
      if (next !== null) state.setSelection(next)
    },
    [store],
  )

  /**
   * 線を引いている最中に、つないでよいかを判定する。false を返すと、React Flow は
   * そのポートに落とせない表示にする。判定そのものはエンティティ層の checkConnection。
   */
  const isValidConnection = useCallback(
    (connection: Connection | Edge) => {
      const endpoints = endpointsOfConnection({
        source: connection.source,
        target: connection.target,
        sourceHandle: connection.sourceHandle ?? null,
        targetHandle: connection.targetHandle ?? null,
      })
      if (endpoints === null) return false
      const { document: current, catalog: currentCatalog } = store.getState()
      return checkConnection(current.graph, currentCatalog, endpoints.source, endpoints.target).ok
    },
    [store],
  )

  const onConnect = useCallback(
    (connection: Connection) => {
      const endpoints = endpointsOfConnection(connection)
      if (endpoints !== null) store.getState().connect(endpoints.source, endpoints.target)
    },
    [store],
  )

  /**
   * Delete キーなどでの削除。ノードと線を、同じ時点の状態からまとめて消す。
   * グループの枠を消したときは、枠だけを消して中のノードは残す。
   */
  const onDelete: OnDelete<CanvasFlowNode, ConnectionFlowEdge> = useCallback(
    ({ nodes: deletedNodes, edges: deletedEdges }) => {
      const nodeIds = deletedNodes
        .map((node) => toEditorNodeId(node.id))
        .filter((id): id is EditorNodeId => id !== null)
      const groupIds = deletedNodes
        .map((node) => parseGroupFlowId(node.id))
        .filter((id): id is GroupId => id !== null)
      const refs = deletedEdges
        .map((edge) => edge.data?.ref)
        .filter((ref): ref is ConnectionRef => ref !== undefined)
      store.getState().deleteElements(nodeIds, refs, groupIds)
    },
    [store],
  )

  /**
   * ドラッグの始まりから終わりまでの編集を、取り消しの 1 回ぶんにまとめる。
   * 動かしている間、位置は何十回も書き込まれるためである。
   */
  const onDragStart = useCallback(() => {
    store.getState().beginHistoryBatch()
  }, [store])

  /**
   * ノードのドラッグを終えたら、グループへの出入りを決める。
   * 枠の中に落としたノードはそのグループに入り、Alt を押しながら枠の外に落としたノードは外れる。
   * 出入りも、ドラッグと同じ取り消しの 1 回ぶんに含める。
   */
  const finishDrag = useCallback(
    (event: { readonly altKey: boolean }, draggedNodes: readonly CanvasFlowNode[]) => {
      const draggedIds = draggedNodes
        .map((node) => toEditorNodeId(node.id))
        .filter((id): id is EditorNodeId => id !== null)
      const state = store.getState()
      if (draggedIds.length > 0) {
        const change = membershipAfterDrag({
          draggedIds,
          detach: event.altKey,
          groups: state.document.layout.groups,
          positions: editorNodePositions(state.document),
          sizes: measuredRef.current,
        })
        if (change.leaves.length > 0) state.removeNodesFromGroups(change.leaves)
        for (const [groupId, ids] of change.joins) store.getState().addNodesToGroup(groupId, ids)
      }
      store.getState().endHistoryBatch()
    },
    [store],
  )
  const onNodeDragStop: OnNodeDrag<CanvasFlowNode> = useCallback(
    (event, _node, draggedNodes) => finishDrag(event, draggedNodes),
    [finishDrag],
  )
  // 範囲選択のあとに出る、選んだノードを囲む枠のドラッグ
  const onSelectionDragStop: SelectionDragHandler<CanvasFlowNode> = useCallback(
    (event, draggedNodes) => finishDrag(event, draggedNodes),
    [finishDrag],
  )

  const closeMenu = useCallback(() => setMenu(null), [])

  const openMenu = useCallback((event: Pick<MouseEvent, 'clientX' | 'clientY'>) => {
    const rect = canvasRef.current?.getBoundingClientRect()
    if (rect === undefined) return
    setMenu({ x: event.clientX - rect.left, y: event.clientY - rect.top })
  }, [])

  /**
   * ノード(または枠)の右クリック。選んでいないものを右クリックしたら、それだけを選び直す
   * (メニューの操作が、右クリックしたものに効くように)。選択の中のものなら選択はそのまま。
   */
  const onNodeContextMenu = useCallback(
    (event: ReactMouseEvent, node: CanvasFlowNode) => {
      event.preventDefault()
      const state = store.getState()
      const groupId = parseGroupFlowId(node.id)
      if (groupId !== null) {
        if (!state.selection.groupIds.includes(groupId)) {
          state.setSelection({ nodeIds: [], edgeIds: [], groupIds: [groupId] })
        }
      } else {
        const id = toEditorNodeId(node.id)
        if (id !== null && !state.selection.nodeIds.includes(id)) {
          state.setSelection({ nodeIds: [id], edgeIds: [], groupIds: [] })
        }
      }
      openMenu(event)
    },
    [store, openMenu],
  )

  const onEdgeContextMenu = useCallback(
    (event: ReactMouseEvent, edge: ConnectionFlowEdge) => {
      event.preventDefault()
      const state = store.getState()
      if (!state.selection.edgeIds.includes(edge.id)) {
        state.setSelection({ nodeIds: [], edgeIds: [edge.id], groupIds: [] })
      }
      openMenu(event)
    },
    [store, openMenu],
  )

  /** 範囲選択の枠の上、または何もない所の右クリック。今の選択に対するメニューを出す */
  const onSelectionContextMenu = useCallback(
    (event: ReactMouseEvent | MouseEvent) => {
      event.preventDefault()
      openMenu(event)
    },
    [openMenu],
  )

  /** 選んでいるものを消す。Delete キーと同じ経路(React Flow の onDelete)を通す */
  const deleteSelection = useCallback(() => {
    const { selection: current } = store.getState()
    void deleteElements({
      nodes: [
        ...current.nodeIds.map((id) => ({ id })),
        ...current.groupIds.map((id) => ({ id: groupFlowId(id) })),
      ],
      edges: current.edgeIds.map((id) => ({ id })),
    })
  }, [store, deleteElements])

  const menuItems = useMemo((): readonly ContextMenuItem[] => {
    const { nodeIds, edgeIds, groupIds } = selection
    const modelNodeCount = nodeIds.filter(
      (id) => !isGraphInputNode(id) && !isGraphOutputNode(id),
    ).length
    const inSomeGroup = nodeIds.some((id) => groupOfNode(document.layout.groups, id) !== undefined)
    return [
      {
        label: '複製',
        shortcut: 'Ctrl+D',
        disabled: modelNodeCount === 0 && groupIds.length === 0,
        onSelect: () => runShortcut(store, 'duplicate'),
      },
      {
        label: 'グループ化',
        shortcut: 'Ctrl+G',
        disabled: nodeIds.length === 0 && groupIds.length === 0,
        onSelect: () => runShortcut(store, 'group'),
      },
      {
        label: 'グループ解除',
        shortcut: 'Ctrl+Shift+G',
        disabled: groupIds.length === 0 && !inSomeGroup,
        onSelect: () => runShortcut(store, 'ungroup'),
      },
      {
        label: '削除',
        shortcut: 'Delete',
        disabled: modelNodeCount === 0 && edgeIds.length === 0 && groupIds.length === 0,
        onSelect: deleteSelection,
      },
    ]
  }, [selection, document.layout.groups, store, deleteSelection])

  useEditingShortcuts(store)

  const onMoveEnd = useCallback(
    (_event: unknown, viewport: Viewport) => {
      store.getState().setViewport(viewport)
    },
    [store],
  )

  const onDragOver = useCallback((event: DragEvent) => {
    if (!isNodeDrag(event.dataTransfer)) return
    // preventDefault しないと、ブラウザは「ここには落とせない」と判断して drop を起こさない
    event.preventDefault()
    event.dataTransfer.dropEffect = 'copy'
  }, [])

  const onDrop = useCallback(
    (event: DragEvent) => {
      const typeId = getDraggedNodeType(event.dataTransfer)
      if (typeId === null) return
      event.preventDefault()
      // 画面上の座標(ピクセル)を、ズームとパンを考慮したキャンバス上の座標に直す
      const position = screenToFlowPosition({ x: event.clientX, y: event.clientY })
      store.getState().addNode(typeId, position)
    },
    [store, screenToFlowPosition],
  )

  return (
    <div className={styles.canvas} ref={canvasRef} onDragOver={onDragOver} onDrop={onDrop}>
      <ReactFlow<CanvasFlowNode, ConnectionFlowEdge>
        nodes={nodes}
        edges={edges}
        nodeTypes={NODE_TYPES}
        onNodesChange={onNodesChange}
        onEdgesChange={onEdgesChange}
        onConnect={onConnect}
        isValidConnection={isValidConnection}
        onDelete={onDelete}
        onNodeDragStart={onDragStart}
        onNodeDragStop={onNodeDragStop}
        onSelectionDragStart={onDragStart}
        onSelectionDragStop={onSelectionDragStop}
        onNodeContextMenu={onNodeContextMenu}
        onEdgeContextMenu={onEdgeContextMenu}
        onSelectionContextMenu={onSelectionContextMenu}
        onPaneContextMenu={onSelectionContextMenu}
        // 画面を動かしたら、メニューは置いていかれるので閉じる
        onMoveStart={closeMenu}
        onMoveEnd={onMoveEnd}
        deleteKeyCode={['Backspace', 'Delete']}
        multiSelectionKeyCode={MULTI_SELECTION_KEYS}
        // 選んだグループの枠がメンバーより手前に出ないよう、重なり順はマッパーの zIndex で決める
        elevateNodesOnSelect={false}
        {...(initialViewport === null ? { fitView: true } : { defaultViewport: initialViewport })}
      >
        <Background />
        <Controls />
        <MiniMap pannable zoomable />
      </ReactFlow>
      {menu !== null && (
        <CanvasContextMenu x={menu.x} y={menu.y} items={menuItems} onClose={closeMenu} />
      )}
    </div>
  )
}
