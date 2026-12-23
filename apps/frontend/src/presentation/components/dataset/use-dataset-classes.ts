import { useEffect, useState } from 'react'

import type { AnnotationKind } from '../../../entity/training/data-spec'
import { useDependencies } from '../../app/dependencies'

/**
 * 選んだデータセットのクラス名(GET /datasets/{dataset_id}/classes)を取得するフック。
 * 学習設定画面で、損失のクラスごとの値(重み・除外・α)の入力欄にクラス名を出し、値の数を照合するのに使う。
 *
 * クラスの数え方は形式(annotation)で変わるので、データセットか形式が変わるたびに取得し直す。
 * データセットを選んでいなければ取得しない(unavailable)。
 */

export type DatasetClassesState =
  /** 取得しない(データセットを選んでいない、学習再開など)。reason は画面に出す説明 */
  | { readonly status: 'unavailable'; readonly reason?: string }
  | { readonly status: 'loading' }
  | { readonly status: 'ready'; readonly classes: readonly string[] }
  | { readonly status: 'error'; readonly message: string }

export function useDatasetClasses(
  datasetId: string,
  annotation: AnnotationKind,
): DatasetClassesState {
  const { datasetApi } = useDependencies()
  // 取得した結果と、それがどのデータセット・形式のものかを一緒に持つ(古い結果を別の選択に出さないため)
  const [fetched, setFetched] = useState<{
    readonly key: string
    readonly state: DatasetClassesState
  } | null>(null)
  const key = `${datasetId}\n${annotation}`

  useEffect(() => {
    if (datasetId === '') return
    // 取得の途中で選択が変わったり、画面が外れたりしたら、古い結果を捨てる
    let cancelled = false
    void datasetApi.classes(datasetId, annotation).then((result) => {
      if (cancelled) return
      setFetched({
        key,
        state: result.ok
          ? { status: 'ready', classes: result.value }
          : { status: 'error', message: result.error.message },
      })
    })
    return () => {
      cancelled = true
    }
  }, [datasetApi, datasetId, annotation, key])

  if (datasetId === '') return { status: 'unavailable' }
  if (fetched === null || fetched.key !== key) return { status: 'loading' }
  return fetched.state
}
