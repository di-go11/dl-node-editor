// @vitest-environment node
import { describe, expect, it } from 'vitest'

import type { Position } from '../../entity/document/document'
import type { NodeGroup } from '../../entity/document/node-group'
import { nodeId } from '../../entity/model-graph/node-id'

import {
  GROUP_PADDING,
  GROUP_TITLE_HEIGHT,
  expandGroupMoves,
  groupRect,
  groupsToFlow,
  membershipAfterDrag,
} from './group-to-flow'

const SIZE = { width: 100, height: 50 }
const positions = new Map<string, Position>([
  ['a', { x: 0, y: 0 }],
  ['b', { x: 200, y: 100 }],
  ['c', { x: 1000, y: 1000 }],
])
const sizes = new Map([...positions.keys()].map((id) => [id, SIZE]))
const group = (id: string, ...nodeIds: string[]): NodeGroup => ({ id, title: id, nodeIds })

describe('groupRect', () => {
  it('メンバーを囲み、余白と題名の帯のぶん広げる', () => {
    expect(groupRect(group('g', 'a', 'b'), positions, sizes)).toEqual({
      x: -GROUP_PADDING,
      y: -GROUP_PADDING - GROUP_TITLE_HEIGHT,
      width: 300 + GROUP_PADDING * 2,
      height: 150 + GROUP_PADDING * 2 + GROUP_TITLE_HEIGHT,
    })
  })

  it('キャンバスにいないメンバーは無視し、誰もいなければ null', () => {
    expect(groupRect(group('g', 'a', 'ghost'), positions, sizes)?.width).toBe(
      100 + GROUP_PADDING * 2,
    )
    expect(groupRect(group('g', 'ghost'), positions, sizes)).toBeNull()
  })
})

describe('groupsToFlow', () => {
  it('枠を奥(zIndex -1)に描き、選択状態とメンバー数を渡す', () => {
    const [node] = groupsToFlow({
      groups: [group('group_1', 'a', 'b', 'ghost')],
      positions,
      sizes,
      selectedGroupIds: ['group_1'],
    })
    expect(node).toMatchObject({
      id: 'group:group_1',
      type: 'nodeGroup',
      zIndex: -1,
      selected: true,
      data: { groupId: 'group_1', title: 'group_1', memberCount: 2 },
    })
  })
})

describe('expandGroupMoves', () => {
  const groups = [group('g', 'a', 'b')]

  it('枠の移動を、メンバーを同じだけ動かすことに読み替える', () => {
    const rect = groupRect(groups[0] as NodeGroup, positions, sizes)
    if (rect === null) throw new Error('枠がありません')
    const moves = expandGroupMoves({
      nodeMoves: [],
      groupMoves: [{ id: 'g', position: { x: rect.x + 10, y: rect.y - 5 } }],
      groups,
      positions,
      sizes,
    })
    expect(moves).toEqual([
      { id: 'a', position: { x: 10, y: -5 } },
      { id: 'b', position: { x: 210, y: 95 } },
    ])
  })

  it('枠と一緒にメンバーも動いたと知らされても、二重には動かさない。枠の外のノードはそのまま動かす', () => {
    const rect = groupRect(groups[0] as NodeGroup, positions, sizes)
    if (rect === null) throw new Error('枠がありません')
    const moves = expandGroupMoves({
      nodeMoves: [
        { id: nodeId('a'), position: { x: 10, y: 0 } },
        { id: nodeId('c'), position: { x: 1010, y: 1000 } },
      ],
      groupMoves: [{ id: 'g', position: { x: rect.x + 10, y: rect.y } }],
      groups,
      positions,
      sizes,
    })
    expect(moves).toEqual([
      { id: 'a', position: { x: 10, y: 0 } },
      { id: 'b', position: { x: 210, y: 100 } },
      { id: 'c', position: { x: 1010, y: 1000 } },
    ])
  })
})

describe('membershipAfterDrag', () => {
  const groups = [group('g', 'a', 'b')]

  it('グループの外のノードを枠の中に落とすと、そのグループに入る', () => {
    const moved = new Map(positions).set('c', { x: 100, y: 40 })
    const change = membershipAfterDrag({
      draggedIds: [nodeId('c')],
      detach: false,
      groups,
      positions: moved,
      sizes,
    })
    expect(change.joins).toEqual(new Map([['g', ['c']]]))
    expect(change.leaves).toEqual([])
  })

  it('メンバーを枠の外に動かしても、Alt なしならグループに入ったまま(枠が広がる)', () => {
    const moved = new Map(positions).set('a', { x: -800, y: -800 })
    const change = membershipAfterDrag({
      draggedIds: [nodeId('a')],
      detach: false,
      groups,
      positions: moved,
      sizes,
    })
    expect(change).toEqual({ joins: new Map(), leaves: [] })
  })

  it('Alt を押しながら残りのメンバーの枠の外に落とすと、グループから外れる', () => {
    const moved = new Map(positions).set('a', { x: -800, y: -800 })
    const change = membershipAfterDrag({
      draggedIds: [nodeId('a')],
      detach: true,
      groups,
      positions: moved,
      sizes,
    })
    expect(change.leaves).toEqual(['a'])
  })

  it('Alt を押していても、枠の中に落としたなら外れない', () => {
    const groupsOfThree = [group('g', 'a', 'b', 'c')]
    const moved = new Map(positions).set('a', { x: 600, y: 600 })
    const change = membershipAfterDrag({
      draggedIds: [nodeId('a')],
      detach: true,
      groups: groupsOfThree,
      positions: moved,
      sizes,
    })
    expect(change.leaves).toEqual([])
  })

  it('枠が重なっていれば、小さいほうに入る', () => {
    const nested = [group('big', 'a', 'c'), group('small', 'b')]
    const moved = new Map(positions).set('x', { x: 200, y: 100 })
    const change = membershipAfterDrag({
      draggedIds: [nodeId('x')],
      detach: false,
      groups: nested,
      positions: moved,
      sizes: new Map(sizes).set('x', SIZE),
    })
    expect(change.joins).toEqual(new Map([['small', ['x']]]))
  })
})
