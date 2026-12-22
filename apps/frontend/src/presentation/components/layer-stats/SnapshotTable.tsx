import type { WeightSnapshotList } from '../../../entity/trained-model/layer-stats'
import {
  formatBytes,
  snapshotReasons,
  snapshotsToCsv,
} from '../../../entity/trained-model/layer-stats'
import { downloadText } from '../history/export-files'

/**
 * 保存した重みのスナップショットの一覧(個数・合計の大きさ・表)と、一覧の CSV の保存。
 * 学習の記録の画面(SnapshotSection)と、進捗画面(学習中に届いた分)で使う。
 * CSV は一覧だけで、重みそのもの(.pt)は含まない
 */
export function SnapshotTable({
  list,
  baseName,
}: {
  readonly list: WeightSnapshotList
  readonly baseName: string
}) {
  return (
    <>
      <p>
        {list.snapshots.length} 個・合計 {formatBytes(list.totalBytes)}{' '}
        <button
          type="button"
          onClick={() =>
            downloadText(`${baseName}_snapshots.csv`, 'text/csv', snapshotsToCsv(list.snapshots))
          }
        >
          一覧を CSV で保存
        </button>
      </p>
      <table>
        <thead>
          <tr>
            <th scope="col">エポック</th>
            <th scope="col">理由</th>
            <th scope="col">精度</th>
            <th scope="col">大きさ</th>
          </tr>
        </thead>
        <tbody>
          {list.snapshots.map((snapshot) => (
            <tr key={snapshot.epoch}>
              <td style={{ textAlign: 'right' }}>{snapshot.epoch}</td>
              <td>{snapshotReasons(snapshot)}</td>
              <td>{snapshot.precision}</td>
              <td style={{ textAlign: 'right' }}>{formatBytes(snapshot.bytes)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </>
  )
}
