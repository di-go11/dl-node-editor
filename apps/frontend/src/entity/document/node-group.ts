import { NODE_ID_PATTERN } from '../model-graph/node-id'

/**
 * ノードのグループ - いくつかのノードを 1 つの枠にまとめて、まとめて動かすためのもの。
 *
 * ## 見た目の情報であって、モデルの意味ではない
 *
 * グループは座標と同じく layout に属する。グループに入れても出しても、
 * モデルの構造(graph)は変わらない。API にも送らない。
 *
 * ## 枠の位置と大きさは持たない
 *
 * 枠はメンバーのノードを囲む大きさに、表示側が毎回計算する(Unity の Shader Graph の
 * グループと同じ)。持つのは「どのノードが入っているか」と題名だけである。
 * 枠の座標を別に持つと、ノードを動かしたときに枠とノードの位置が食い違いうる。
 *
 * ## 規則
 *
 * - 1 つのノードが入れるグループは 1 つだけ(グループの入れ子はない)
 * - メンバーのいなくなったグループは消す(空の枠は大きさを決められない)
 *
 * 以下の関数はすべて、この 2 つを保ったまま新しい配列を返す。
 */

/** グループの ID。ノード ID と同じ文字種(英数字と - _)にする */
export type GroupId = string

export type NodeGroup = {
  readonly id: GroupId
  /** 枠の上に出す題名。空でもよい */
  readonly title: string
  /**
   * メンバーのノード ID。Input / Output の予約 ID も入れられる。
   * 座標の表(layout.positions)と同じく、ただの文字列で持つ。
   */
  readonly nodeIds: readonly string[]
}

export const GROUP_ID_PATTERN = NODE_ID_PATTERN

export const DEFAULT_GROUP_TITLE = 'Group'

/** group_1, group_2 … のうち、まだ使われていない最小の番号の ID */
export function nextGroupId(groups: readonly NodeGroup[]): GroupId {
  const used = new Set(groups.map((group) => group.id))
  for (let n = 1; ; n += 1) {
    const candidate = `group_${n}`
    if (!used.has(candidate)) return candidate
  }
}

/** nodeId が入っているグループ。どこにも入っていなければ undefined */
export function groupOfNode(groups: readonly NodeGroup[], nodeId: string): NodeGroup | undefined {
  return groups.find((group) => group.nodeIds.includes(nodeId))
}

export function findGroup(groups: readonly NodeGroup[], id: GroupId): NodeGroup | undefined {
  return groups.find((group) => group.id === id)
}

/** ノードをどのグループからも外す。メンバーのいなくなったグループは消す */
export function removeFromGroups(
  groups: readonly NodeGroup[],
  nodeIds: readonly string[],
): readonly NodeGroup[] {
  if (nodeIds.length === 0) return groups
  const removed = new Set(nodeIds)
  return groups
    .map((group) => ({ ...group, nodeIds: group.nodeIds.filter((id) => !removed.has(id)) }))
    .filter((group) => group.nodeIds.length > 0)
}

/**
 * ノードを新しいグループにまとめる。ほかのグループに入っていたノードは、そこから移す。
 * ノードが 1 つもなければ何もしない(id は null)。
 */
export function createGroup(
  groups: readonly NodeGroup[],
  nodeIds: readonly string[],
  title: string = DEFAULT_GROUP_TITLE,
): { readonly groups: readonly NodeGroup[]; readonly id: GroupId | null } {
  const members = [...new Set(nodeIds)]
  if (members.length === 0) return { groups, id: null }
  const rest = removeFromGroups(groups, members)
  const id = nextGroupId(rest)
  return { groups: [...rest, { id, title, nodeIds: members }], id }
}

/**
 * ノードを既存のグループに入れる。ほかのグループに入っていたノードは、そこから移す。
 * そのグループがなければ何もしない。
 */
export function addToGroup(
  groups: readonly NodeGroup[],
  groupId: GroupId,
  nodeIds: readonly string[],
): readonly NodeGroup[] {
  const target = findGroup(groups, groupId)
  if (target === undefined || nodeIds.length === 0) return groups
  const added = nodeIds.filter((id) => !target.nodeIds.includes(id))
  if (added.length === 0) return groups

  // ほかのグループからは外す。それで空になったグループは消える。並び順(重なり順)は保つ
  const moved = new Set(added)
  return groups
    .map((group) =>
      group.id === groupId
        ? { ...group, nodeIds: [...group.nodeIds, ...added] }
        : { ...group, nodeIds: group.nodeIds.filter((id) => !moved.has(id)) },
    )
    .filter((group) => group.nodeIds.length > 0)
}

/** グループを解く(枠だけを消し、ノードは残す) */
export function dissolveGroups(
  groups: readonly NodeGroup[],
  groupIds: readonly GroupId[],
): readonly NodeGroup[] {
  if (groupIds.length === 0) return groups
  return groups.filter((group) => !groupIds.includes(group.id))
}

export function setGroupTitle(
  groups: readonly NodeGroup[],
  groupId: GroupId,
  title: string,
): readonly NodeGroup[] {
  return groups.map((group) => (group.id === groupId ? { ...group, title } : group))
}

/** ノードの ID が変わったとき、メンバーの ID も書き換える */
export function renameGroupMember(
  groups: readonly NodeGroup[],
  from: string,
  to: string,
): readonly NodeGroup[] {
  return groups.map((group) =>
    group.nodeIds.includes(from)
      ? { ...group, nodeIds: group.nodeIds.map((id) => (id === from ? to : id)) }
      : group,
  )
}

/**
 * 外から来たグループの並び(保存ファイル)を、規則を満たす形に直す。
 *
 * 手で書き換えたファイルなどで、ID が重なっていたり、1 つのノードが 2 つのグループに
 * 入っていたりしうる。読み込みを失敗させるほどの誤りではないので、先に現れたほうを残す。
 */
export function normalizeGroups(groups: readonly NodeGroup[]): readonly NodeGroup[] {
  const seenGroups = new Set<GroupId>()
  const seenNodes = new Set<string>()
  const result: NodeGroup[] = []
  for (const group of groups) {
    if (seenGroups.has(group.id)) continue
    seenGroups.add(group.id)
    const nodeIds = group.nodeIds.filter((id) => {
      if (seenNodes.has(id)) return false
      seenNodes.add(id)
      return true
    })
    if (nodeIds.length > 0) result.push({ ...group, nodeIds })
  }
  return result
}
