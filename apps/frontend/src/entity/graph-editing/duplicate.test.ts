// @vitest-environment node
import { describe, expect, it } from 'vitest'

import { nodeId } from '../model-graph/node-id'
import { GRAPH_INPUT, nodeOutput } from '../model-graph/port'
import { validSegnetGraph } from '../validation/test-fixtures'

import { duplicateNodes } from './duplicate'

describe('duplicateNodes', () => {
  it('複製を末尾に足し、既存のノードの並び順は変えない', () => {
    const graph = validSegnetGraph()
    const { graph: next, idMap } = duplicateNodes(graph, [nodeId('relu1')])
    expect(next.nodes.map((node) => node.id)).toEqual([
      ...graph.nodes.map((node) => node.id),
      'activation_1',
    ])
    expect(idMap).toEqual(new Map([['relu1', 'activation_1']]))
  })

  it('<層の種類>_<番号> の、使われていない最小の番号を振る', () => {
    // conv1 と out_conv はどちらも conv2d。conv2d_1, conv2d_2 になる
    const { idMap } = duplicateNodes(validSegnetGraph(), [nodeId('out_conv'), nodeId('conv1')])
    // 並び順は選んだ順ではなく、グラフの並び順
    expect([...idMap]).toEqual([
      ['conv1', 'conv2d_1'],
      ['out_conv', 'conv2d_2'],
    ])
  })

  it('パラメータをそのまま写す', () => {
    const graph = validSegnetGraph()
    const { graph: next, idMap } = duplicateNodes(graph, [nodeId('conv1')])
    const copy = next.nodes.find((node) => node.id === idMap.get(nodeId('conv1')))
    expect(copy?.spec).toEqual(graph.nodes[0]?.spec)
  })

  it('複製するノード同士の接続だけを写し、複製の側につなぎ直す', () => {
    const { graph: next, idMap } = duplicateNodes(validSegnetGraph(), [
      nodeId('pool1'),
      nodeId('unpool1'),
    ])
    const pool = idMap.get(nodeId('pool1'))
    const unpool = next.nodes.find((node) => node.id === idMap.get(nodeId('unpool1')))
    if (pool === undefined) throw new Error('pool1 が複製されていません')
    expect(unpool?.inputs).toEqual([
      { port: 'x', source: nodeOutput(pool, 'y') },
      { port: 'indices', source: nodeOutput(pool, 'indices') },
    ])
    // pool1 の入力(bn1 から)は外からの接続なので写さない
    expect(next.nodes.find((node) => node.id === pool)?.inputs).toEqual([])
  })

  it('グラフ入力からの接続と、モデルの出力は写さない', () => {
    const graph = validSegnetGraph()
    const { graph: next, idMap } = duplicateNodes(graph, [nodeId('conv1'), nodeId('out_conv')])
    for (const copy of idMap.values()) {
      const node = next.nodes.find((candidate) => candidate.id === copy)
      expect(node?.inputs.some((input) => input.source === GRAPH_INPUT)).toBe(false)
    }
    expect(next.outputs).toEqual(graph.outputs)
  })

  it('知らない ID だけなら、同じグラフをそのまま返す', () => {
    const graph = validSegnetGraph()
    const result = duplicateNodes(graph, [nodeId('ghost')])
    expect(result.graph).toBe(graph)
    expect(result.idMap.size).toBe(0)
  })
})
