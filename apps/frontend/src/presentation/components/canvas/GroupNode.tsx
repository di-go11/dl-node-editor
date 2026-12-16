import type { NodeProps } from '@xyflow/react'
import { memo, useState } from 'react'

import type { GroupFlowNode } from '../../mappers/group-to-flow'
import { useEditorStore } from '../../stores/editor-store-context'

import styles from './Canvas.module.css'
import { MULTI_SELECT_TARGET_CLASS } from './multi-select'

/**
 * グループの枠(React Flow のカスタムノード)。メンバーのノードの奥に描く。
 *
 * 枠の位置と大きさは mappers/group-to-flow.ts がメンバーから計算して渡してくる。
 * この部品は枠を描き、題名の書き換えだけを受け持つ(題名をダブルクリックすると入力欄になる)。
 */
function GroupNodeComponent({ data, selected }: NodeProps<GroupFlowNode>) {
  const setGroupTitle = useEditorStore((state) => state.setGroupTitle)
  const [draft, setDraft] = useState<string | null>(null)

  const commit = (): void => {
    if (draft !== null && draft !== data.title) setGroupTitle(data.groupId, draft.trim())
    setDraft(null)
  }

  return (
    <div
      className={[MULTI_SELECT_TARGET_CLASS, styles.group, selected ? styles.groupSelected : '']
        .filter(Boolean)
        .join(' ')}
      data-testid={`group-node-${data.groupId}`}
    >
      <div className={styles.groupTitle}>
        {draft === null ? (
          <span
            className={styles.groupTitleText}
            title="ダブルクリックで題名を変える"
            onDoubleClick={(event) => {
              // キャンバスのダブルクリック(拡大)を起こさない
              event.stopPropagation()
              setDraft(data.title)
            }}
          >
            {data.title === '' ? '(無題のグループ)' : data.title}
          </span>
        ) : (
          <input
            // nodrag: 入力欄の中でのドラッグ(文字の選択)で、枠が動かないようにする
            className={`nodrag ${styles.groupTitleInput}`}
            aria-label="グループの題名"
            value={draft}
            autoFocus
            onChange={(event) => setDraft(event.target.value)}
            onBlur={commit}
            onKeyDown={(event) => {
              if (event.key === 'Enter') commit()
              if (event.key === 'Escape') setDraft(null)
            }}
          />
        )}
        <span className={styles.groupCount}>{data.memberCount}</span>
      </div>
    </div>
  )
}

export const GroupNode = memo(GroupNodeComponent)
