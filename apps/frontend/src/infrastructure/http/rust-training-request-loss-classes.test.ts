// @vitest-environment node
import { describe, expect, it } from 'vitest'

import { LOSS_TYPES } from '../../entity/training/loss'
import { toStartTrainingRequestJson } from '../../entity/training/proto-json/convert'
import { defaultTrainingSettings } from '../../entity/training/training-settings'
import { defaultVariant } from '../../entity/training/variant'
import { validSegnetGraph } from '../../entity/validation/test-fixtures'

import {
  fromRustModelConfig,
  toRustResumeTrainingRequest,
  toRustStartTrainingRequest,
} from './rust-training-request'

/**
 * 損失のクラスごとの値の、Rust の HTTP API の形との変換(docs/issues/2026-12-23/損失のクラスごとの重みと除外.md)。
 * 種類は type に、クラスごとの値はパラメータと同じ階層に並ぶ。
 */

const settings = {
  ...defaultTrainingSettings(),
  datasetId: 'dataset-1',
  device: 'cpu',
  lossClasses: { classWeights: [0.05, 1, 9], excludedClasses: [0], classAlpha: null },
}

describe('損失のクラスごとの値(Rust の形)', () => {
  it('学習開始では、選んだ損失の値だけを送る', () => {
    const sent = toRustStartTrainingRequest(
      toStartTrainingRequestJson(validSegnetGraph(), settings),
    )
    expect(sent.ok && sent.value.loss).toEqual({
      type: 'cross_entropy',
      class_weights: [0.05, 1, 9],
    })

    const dice = toRustStartTrainingRequest(
      toStartTrainingRequestJson(validSegnetGraph(), {
        ...settings,
        loss: defaultVariant(LOSS_TYPES, 'dice'),
      }),
    )
    expect(dice.ok && dice.value.loss).toEqual({ type: 'dice', excluded_classes: [0] })
  })

  it('学習再開でも送る', () => {
    const sent = toRustResumeTrainingRequest(settings)
    expect(sent.ok && sent.value.loss).toEqual({
      type: 'cross_entropy',
      class_weights: [0.05, 1, 9],
    })
  })

  it('保存済みの設定(GET /models/{id}/config)から読み戻せる', () => {
    const sent = toRustStartTrainingRequest(
      toStartTrainingRequestJson(validSegnetGraph(), settings),
    )
    if (!sent.ok) throw new Error(sent.message)
    const { model_graph: _graph, dataset_id: _dataset, ...config } = sent.value
    const back = fromRustModelConfig(config)
    expect(back.ok && back.value.lossClasses).toEqual({
      classWeights: [0.05, 1, 9],
      excludedClasses: [],
      classAlpha: null,
    })
  })
})
