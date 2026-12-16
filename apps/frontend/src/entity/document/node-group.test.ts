// @vitest-environment node
import { describe, expect, it } from 'vitest'

import type { NodeGroup } from './node-group'
import {
  addToGroup,
  createGroup,
  dissolveGroups,
  groupOfNode,
  nextGroupId,
  normalizeGroups,
  removeFromGroups,
  renameGroupMember,
  setGroupTitle,
} from './node-group'

const group = (id: string, ...nodeIds: string[]): NodeGroup => ({ id, title: id, nodeIds })

describe('createGroup', () => {
  it('新しいグループを末尾に足し、使われていない最小の番号の ID を振る', () => {
    const result = createGroup([group('group_1', 'a')], ['b', 'c'])
    expect(result.id).toBe('group_2')
    expect(result.groups).toEqual([
      group('group_1', 'a'),
      { id: 'group_2', title: 'Group', nodeIds: ['b', 'c'] },
    ])
  })

  it('ほかのグループに入っていたノードは移す。空になったグループは消える', () => {
    const result = createGroup([group('group_1', 'a'), group('group_2', 'b', 'c')], ['a', 'b'])
    expect(result.groups.map((g) => [g.id, g.nodeIds])).toEqual([
      ['group_2', ['c']],
      ['group_1', ['a', 'b']],
    ])
  })

  it('ノードがなければ何もしない', () => {
    const groups = [group('group_1', 'a')]
    expect(createGroup(groups, [])).toEqual({ groups, id: null })
  })

  it('同じノードを 2 回渡しても 1 回だけ入れる', () => {
    expect(createGroup([], ['a', 'a']).groups[0]?.nodeIds).toEqual(['a'])
  })
})

describe('addToGroup', () => {
  it('既存のグループに足し、元のグループからは外す。並び順(重なり順)は保つ', () => {
    const groups = [group('group_1', 'a', 'x'), group('group_2', 'b')]
    expect(addToGroup(groups, 'group_2', ['a'])).toEqual([
      group('group_1', 'x'),
      { ...group('group_2', 'b'), nodeIds: ['b', 'a'] },
    ])
  })

  it('知らないグループや、もう入っているノードなら同じ配列を返す', () => {
    const groups = [group('group_1', 'a')]
    expect(addToGroup(groups, 'ghost', ['b'])).toBe(groups)
    expect(addToGroup(groups, 'group_1', ['a'])).toBe(groups)
  })
})

describe('removeFromGroups / dissolveGroups', () => {
  it('ノードを外す。空になったグループは消える', () => {
    const groups = [group('group_1', 'a', 'b'), group('group_2', 'c')]
    expect(removeFromGroups(groups, ['a', 'c'])).toEqual([group('group_1', 'b')])
  })

  it('グループを解いてもノードの情報は持っていないので、グループが消えるだけ', () => {
    const groups = [group('group_1', 'a'), group('group_2', 'b')]
    expect(dissolveGroups(groups, ['group_1'])).toEqual([group('group_2', 'b')])
  })
})

describe('その他の操作', () => {
  it('groupOfNode はノードの入っているグループを返す', () => {
    const groups = [group('group_1', 'a'), group('group_2', 'b')]
    expect(groupOfNode(groups, 'b')?.id).toBe('group_2')
    expect(groupOfNode(groups, 'z')).toBeUndefined()
  })

  it('nextGroupId は空いている最小の番号', () => {
    expect(nextGroupId([group('group_2', 'a')])).toBe('group_1')
  })

  it('renameGroupMember はメンバーの ID を書き換える', () => {
    expect(renameGroupMember([group('group_1', 'a', 'b')], 'a', 'z')).toEqual([
      group('group_1', 'z', 'b'),
    ])
  })

  it('setGroupTitle は題名を変える', () => {
    expect(setGroupTitle([group('group_1', 'a')], 'group_1', 'encoder')[0]?.title).toBe('encoder')
  })
})

describe('normalizeGroups(保存ファイルの読み込み)', () => {
  it('ID の重なり・2 つのグループに入ったノード・空のグループを、先に現れたほうを残して直す', () => {
    const groups = [
      group('group_1', 'a', 'b'),
      group('group_1', 'c'),
      group('group_2', 'b', 'd'),
      group('group_3', 'a'),
    ]
    expect(normalizeGroups(groups)).toEqual([group('group_1', 'a', 'b'), group('group_2', 'd')])
  })
})
