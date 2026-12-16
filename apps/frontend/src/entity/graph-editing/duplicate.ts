import type { GraphNode, ModelGraph, NodeInput } from '../model-graph/model-graph'
import type { NodeId } from '../model-graph/node-id'
import { isValidNodeIdFormat, nextNodeId, RESERVED_NODE_IDS } from '../model-graph/node-id'
import type { PortRef } from '../model-graph/port'

/**
 * ノードを複製する(Ctrl+D)。
 *
 *   - 複製は nodes の末尾に、元のノードの並び順のまま足す。既存のノードの並び順は変えない
 *     (並び順は重みの対応を決めるため。指示書 7.3)
 *   - ID は新しく振る。'<層の種類>_<番号>' で、まだ使われていない最小の番号にする(createNode と同じ規則)
 *   - パラメータはそのまま写す
 *   - 接続は「複製するノード同士」のものだけを写し、複製の側につなぎ直す。
 *     外から入ってくる接続(Input からの線を含む)と、モデルの出力(Output への線)は写さない。
 *     写すと、1 本しかつなげない入力ポートの先や、1 つしかないモデルの出力を取り合うことになる。
 *
 * 知らない ID は無視する。1 つも複製できなければ、受け取ったグラフをそのまま返す。
 */
export type DuplicateResult = {
  readonly graph: ModelGraph
  /** 元のノード ID → 複製のノード ID(複製した順) */
  readonly idMap: ReadonlyMap<NodeId, NodeId>
}

/** 層の種類を ID の接頭辞に使う。ID に使えない文字を含む種類(読み込んだファイルの誤り)なら 'node' */
function prefixOf(node: GraphNode): string {
  return isValidNodeIdFormat(node.spec.kind) ? node.spec.kind : 'node'
}

export function duplicateNodes(graph: ModelGraph, ids: readonly NodeId[]): DuplicateResult {
  const selected = new Set<string>(ids)
  // 並び順は graph.nodes の順にそろえる(選んだ順ではなく)
  const originals = graph.nodes.filter((node) => selected.has(node.id))
  if (originals.length === 0) return { graph, idMap: new Map() }

  const used = new Set<string>([...graph.nodes.map((node) => node.id), ...RESERVED_NODE_IDS])
  const idMap = new Map<NodeId, NodeId>()
  for (const node of originals) {
    const id = nextNodeId(prefixOf(node), used)
    used.add(id)
    idMap.set(node.id, id)
  }

  /** 複製するノード同士の接続なら、複製の側を指すよう書き換える。外からの接続なら null */
  const remap = (source: PortRef): PortRef | null => {
    if (source.kind !== 'node-output') return null
    const copied = idMap.get(source.nodeId)
    return copied === undefined ? null : { ...source, nodeId: copied }
  }

  const copies = originals.map((node): GraphNode => {
    const inputs = node.inputs.flatMap((input): NodeInput[] => {
      const source = remap(input.source)
      return source === null ? [] : [{ port: input.port, source }]
    })
    return { id: idMap.get(node.id) ?? node.id, spec: node.spec, inputs }
  })

  return { graph: { ...graph, nodes: [...graph.nodes, ...copies] }, idMap }
}
