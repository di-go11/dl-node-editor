import type { Dimensions, Node, XYPosition } from '@xyflow/react'

import type { Position } from '../../entity/document/document'
import type { GroupId, NodeGroup } from '../../entity/document/node-group'
import type { EditorNodeId } from '../../entity/graph-editing/endpoint'

import { groupFlowId } from './flow-ids'

/**
 * ノードのグループ → React Flow のノード(枠)。
 *
 * ## 枠は「メンバーを囲む四角」として毎回計算する
 *
 * 文書はグループの位置と大きさを持たない(entity/document/node-group.ts)。
 * メンバーの座標と、React Flow が測ったノードの大きさから、ここで枠を決める。
 * ノードを動かせば枠も付いてくるし、メンバーを足せば枠が広がる。
 *
 * ## 枠をドラッグしたら、メンバーを同じだけ動かす
 *
 * 枠は React Flow の普通のノードとして描く(親子関係の parentId は使わない)。
 * parentId を使うと子の座標が親からの相対座標になり、文書の座標(絶対座標)と
 * 変換し続けることになるためである。代わりに、枠が動いたという通知を
 * 「メンバーがそれぞれ同じだけ動いた」に読み替える(expandGroupMoves)。
 */

export const GROUP_NODE_TYPE = 'nodeGroup'

/** 枠とメンバーの間の余白 */
export const GROUP_PADDING = 24
/** 枠の上の、題名を出す帯の高さ */
export const GROUP_TITLE_HEIGHT = 32
/** まだ大きさを測っていないノードの仮の大きさ */
export const UNMEASURED_NODE_SIZE: Dimensions = { width: 160, height: 80 }

export type GroupNodeData = {
  readonly groupId: GroupId
  readonly title: string
  readonly memberCount: number
}

export type GroupFlowNode = Node<GroupNodeData, typeof GROUP_NODE_TYPE>

export type Rect = {
  readonly x: number
  readonly y: number
  readonly width: number
  readonly height: number
}

/**
 * グループの枠の四角。メンバーが 1 つもキャンバスにいなければ null。
 *
 * positions はキャンバスにあるノードの座標(entity/document/node-position.ts の
 * editorNodePositions)。そこにない ID(消えたノードなど)は無視する。
 */
export function groupRect(
  group: NodeGroup,
  positions: ReadonlyMap<string, Position>,
  sizes: ReadonlyMap<string, Dimensions>,
): Rect | null {
  let left = Infinity
  let top = Infinity
  let right = -Infinity
  let bottom = -Infinity
  for (const id of group.nodeIds) {
    const position = positions.get(id)
    if (position === undefined) continue
    const size = sizes.get(id) ?? UNMEASURED_NODE_SIZE
    left = Math.min(left, position.x)
    top = Math.min(top, position.y)
    right = Math.max(right, position.x + size.width)
    bottom = Math.max(bottom, position.y + size.height)
  }
  if (left === Infinity) return null
  return {
    x: left - GROUP_PADDING,
    y: top - GROUP_PADDING - GROUP_TITLE_HEIGHT,
    width: right - left + GROUP_PADDING * 2,
    height: bottom - top + GROUP_PADDING * 2 + GROUP_TITLE_HEIGHT,
  }
}

export type GroupsToFlowInput = {
  readonly groups: readonly NodeGroup[]
  readonly positions: ReadonlyMap<string, Position>
  readonly sizes: ReadonlyMap<string, Dimensions>
  readonly selectedGroupIds: readonly GroupId[]
}

/**
 * グループの枠の並び。layout.groups の順に、ノードより奥に描く。
 *
 * 重なり順は zIndex で決める。React Flow は選んだノードを手前に出す(elevateNodesOnSelect)が、
 * 枠が手前に出るとメンバーが隠れてしまう。キャンバスではそれを切り、枠をいつも奥に置く。
 */
export function groupsToFlow(input: GroupsToFlowInput): readonly GroupFlowNode[] {
  return input.groups.flatMap((group): GroupFlowNode[] => {
    const rect = groupRect(group, input.positions, input.sizes)
    if (rect === null) return []
    const size = { width: rect.width, height: rect.height }
    return [
      {
        id: groupFlowId(group.id),
        type: GROUP_NODE_TYPE,
        position: { x: rect.x, y: rect.y },
        width: rect.width,
        height: rect.height,
        // 大きさはこちらで決めている。渡しておけば、React Flow が描画のたびに測り直さない
        measured: size,
        zIndex: -1,
        selected: input.selectedGroupIds.includes(group.id),
        data: {
          groupId: group.id,
          title: group.title,
          memberCount: group.nodeIds.filter((id) => input.positions.has(id)).length,
        },
      },
    ]
  })
}

/**
 * 枠の移動を、メンバーの移動に読み替える。
 *
 * React Flow は枠の新しい左上の座標を知らせてくる。今の枠の左上との差だけ、
 * メンバーをそれぞれ動かす。枠とメンバーを一緒に選んでドラッグした場合は、
 * React Flow はメンバーの移動も知らせてくるので、二重に動かさないよう、
 * 枠が動かしたメンバーについての通知は捨てる。
 *
 * 枠の位置は描画したときの値ではなく、引数の positions(今の状態)から計算し直す。
 * 描画が追いつく前に次のマウスの移動が来ても、ずれが積み重ならないようにするためである。
 */
export function expandGroupMoves(input: {
  readonly nodeMoves: readonly { readonly id: EditorNodeId; readonly position: XYPosition }[]
  readonly groupMoves: readonly { readonly id: GroupId; readonly position: XYPosition }[]
  readonly groups: readonly NodeGroup[]
  readonly positions: ReadonlyMap<string, Position>
  readonly sizes: ReadonlyMap<string, Dimensions>
}): readonly { readonly id: EditorNodeId; readonly position: XYPosition }[] {
  const moves = new Map<string, { id: EditorNodeId; position: XYPosition }>()

  for (const groupMove of input.groupMoves) {
    const group = input.groups.find((candidate) => candidate.id === groupMove.id)
    if (group === undefined) continue
    const rect = groupRect(group, input.positions, input.sizes)
    if (rect === null) continue
    const dx = groupMove.position.x - rect.x
    const dy = groupMove.position.y - rect.y
    for (const id of group.nodeIds) {
      const position = input.positions.get(id)
      if (position === undefined || moves.has(id)) continue
      // positions のキーは editorNodePositions が作ったエディタのノード ID だけである
      moves.set(id, {
        id: id as EditorNodeId,
        position: { x: position.x + dx, y: position.y + dy },
      })
    }
  }

  for (const move of input.nodeMoves) {
    if (!moves.has(move.id)) moves.set(move.id, move)
  }
  return [...moves.values()]
}

function contains(rect: Rect, point: XYPosition): boolean {
  return (
    point.x >= rect.x &&
    point.x <= rect.x + rect.width &&
    point.y >= rect.y &&
    point.y <= rect.y + rect.height
  )
}

export type GroupMembershipChange = {
  /** グループに入れるノード(グループ → ノード) */
  readonly joins: ReadonlyMap<GroupId, readonly EditorNodeId[]>
  /** グループから外すノード */
  readonly leaves: readonly EditorNodeId[]
}

/**
 * ノードのドラッグを終えたときに、グループへの出入りを決める。
 *
 * - グループに入っていないノードを、枠の中に落とした(ノードの中心が枠の中) → そのグループに入る。
 *   枠が重なっていれば、小さいほう(より内側に見えるほう)に入れる
 * - detach(Alt キー)を押しながら、グループに入っているノードを枠の外に落とした → グループから外れる。
 *   「枠の外」は、そのノードを除いた残りのメンバーで計算した枠の外を指す
 *   (そのノードを含めると、枠はいつもノードを囲むように広がるため)。外れたあと
 *   別の枠の中にあれば、そちらに入る
 *
 * Alt なしで枠の外へ動かしたときは、グループに入ったまま枠が広がる(Unity の Shader Graph と同じ)。
 */
export function membershipAfterDrag(input: {
  readonly draggedIds: readonly EditorNodeId[]
  readonly detach: boolean
  readonly groups: readonly NodeGroup[]
  readonly positions: ReadonlyMap<string, Position>
  readonly sizes: ReadonlyMap<string, Dimensions>
}): GroupMembershipChange {
  const { groups, positions, sizes } = input
  const joins = new Map<GroupId, EditorNodeId[]>()
  const leaves: EditorNodeId[] = []
  const dragged = new Set<string>(input.draggedIds)

  const centerOf = (id: string): XYPosition | null => {
    const position = positions.get(id)
    if (position === undefined) return null
    const size = sizes.get(id) ?? UNMEASURED_NODE_SIZE
    return { x: position.x + size.width / 2, y: position.y + size.height / 2 }
  }

  // 一緒に動かしたノードは枠の計算に含めない(まとめて枠の外に出したとき、互いを囲んでしまわないように)
  const rectWithout = (group: NodeGroup): Rect | null =>
    groupRect(
      { ...group, nodeIds: group.nodeIds.filter((member) => !dragged.has(member)) },
      positions,
      sizes,
    )

  for (const id of input.draggedIds) {
    const center = centerOf(id)
    if (center === null) continue
    const current = groups.find((group) => group.nodeIds.includes(id))

    if (current !== undefined) {
      if (!input.detach) continue
      const rest = rectWithout(current)
      if (rest !== null && contains(rest, center)) continue
      leaves.push(id)
    }

    const target = groups
      .filter((group) => group.id !== current?.id)
      .flatMap((group) => {
        const rect = rectWithout(group)
        return rect !== null && contains(rect, center)
          ? [{ group, area: rect.width * rect.height }]
          : []
      })
      .sort((a, b) => a.area - b.area)[0]
    if (target !== undefined) {
      joins.set(target.group.id, [...(joins.get(target.group.id) ?? []), id])
    }
  }

  return { joins, leaves }
}
