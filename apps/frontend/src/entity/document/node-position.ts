import { GRAPH_INPUT_NODE, GRAPH_OUTPUT_NODE } from '../graph-editing/endpoint'

import type { EditorDocument, Position } from './document'

/**
 * エディタ上のノードの座標を引く(保存された座標がなければ仮の置き場所)。
 *
 * キャンバスの描画(presentation/mappers/graph-to-flow.ts)と、座標を使う編集操作
 * (複製したノードを元のノードの少し右下に置く、など)が同じ座標を使うよう、ここにまとめている。
 */

/** 座標が保存されていない Input / Output の置き場所 */
export const DEFAULT_GRAPH_IO_POSITIONS: Readonly<Record<string, Position>> = {
  [GRAPH_INPUT_NODE]: { x: 0, y: 0 },
  [GRAPH_OUTPUT_NODE]: { x: 900, y: 0 },
}

/**
 * 座標が保存されていないノードの仮の置き場所。
 * 重ならないよう、並び順に少しずつずらす。きちんとした自動配置は auto-layout.ts が行う。
 */
export function fallbackPosition(index: number): Position {
  return { x: 200 + index * 40, y: 160 + index * 40 }
}

/**
 * エディタ上のすべてのノード(Input、モデルのノード、Output)の座標。
 * 並びは Input → graph.nodes の順 → Output。
 */
export function editorNodePositions(document: EditorDocument): ReadonlyMap<string, Position> {
  const { graph, layout } = document
  const positionOf = (id: string, fallback: Position): Position =>
    layout.positions.get(id) ?? fallback

  const positions = new Map<string, Position>()
  positions.set(
    GRAPH_INPUT_NODE,
    positionOf(GRAPH_INPUT_NODE, DEFAULT_GRAPH_IO_POSITIONS[GRAPH_INPUT_NODE] ?? { x: 0, y: 0 }),
  )
  graph.nodes.forEach((node, index) => {
    positions.set(node.id, positionOf(node.id, fallbackPosition(index)))
  })
  positions.set(
    GRAPH_OUTPUT_NODE,
    positionOf(GRAPH_OUTPUT_NODE, DEFAULT_GRAPH_IO_POSITIONS[GRAPH_OUTPUT_NODE] ?? { x: 0, y: 0 }),
  )
  return positions
}
