import { describe, expect, it } from 'vitest'

import { defaultVariant } from './variant'
import { LOSS_TYPES } from './loss'
import {
  defaultLossClassSettings,
  lossClassSettingsFromJson,
  lossClassValuesToJson,
} from './loss-classes'
import { trainingSettingsFromJson, trainingSettingsToJson } from './proto-json/convert'
import { trainingSettingsJsonSchema } from './proto-json/schema'
import { defaultTrainingSettings } from './training-settings'

/**
 * 損失のクラスごとの値(docs/issues/2026-12-23/損失のクラスごとの重みと除外.md)の、JSON との変換。
 */

const settings = {
  classWeights: [0.05, 1, 9],
  excludedClasses: [0],
  classAlpha: [0.1, 0.5, 0.9],
}

describe('lossClassValuesToJson', () => {
  it('選んだ損失で使う値だけを、proto のキーで書く', () => {
    expect(lossClassValuesToJson('cross_entropy', settings)).toEqual({
      class_weights: [0.05, 1, 9],
    })
    expect(lossClassValuesToJson('dice', settings)).toEqual({ excluded_classes: [0] })
    expect(lossClassValuesToJson('combo', settings)).toEqual({ excluded_classes: [0] })
    expect(lossClassValuesToJson('focal', settings)).toEqual({ class_alpha: [0.1, 0.5, 0.9] })
    expect(lossClassValuesToJson('boundary', settings)).toEqual({})
  })

  it('使わない(null・空)ときはキーを書かない', () => {
    const none = defaultLossClassSettings()
    for (const kind of ['cross_entropy', 'dice', 'focal', 'combo'] as const) {
      expect(lossClassValuesToJson(kind, none)).toEqual({})
    }
  })

  it('lossClassSettingsFromJson で戻る(書いてない値は使わない)', () => {
    expect(lossClassSettingsFromJson({ class_weights: [1, 2] })).toEqual({
      classWeights: [1, 2],
      excludedClasses: [],
      classAlpha: null,
    })
    expect(lossClassSettingsFromJson({})).toEqual(defaultLossClassSettings())
  })
})

describe('学習設定の JSON(保存ファイル・送信)', () => {
  it('クラスごとの値は loss のメッセージの中に書き、往復で戻る', () => {
    const input = {
      ...defaultTrainingSettings(),
      loss: defaultVariant(LOSS_TYPES, 'focal'),
      lossClasses: { classWeights: [0.1, 1], excludedClasses: [], classAlpha: [0.2, 0.8] },
    }
    const json = trainingSettingsToJson(input)
    expect(json.loss).toEqual({ focal: { gamma: 2, alpha: 0.25, class_alpha: [0.2, 0.8] } })

    const parsed = trainingSettingsJsonSchema.parse(JSON.parse(JSON.stringify(json)))
    const back = trainingSettingsFromJson(parsed)
    expect(back.loss).toEqual(input.loss)
    // 選んでいない損失の値(class_weights)は書かないので、読み直すと使わない状態になる
    expect(back.lossClasses).toEqual({
      classWeights: null,
      excludedClasses: [],
      classAlpha: [0.2, 0.8],
    })
  })

  it('この機能より前の保存ファイル(配列なし)は、使わないとして読む', () => {
    const parsed = trainingSettingsJsonSchema.parse(
      JSON.parse(JSON.stringify(trainingSettingsToJson(defaultTrainingSettings()))),
    )
    expect(trainingSettingsFromJson(parsed).lossClasses).toEqual(defaultLossClassSettings())
  })

  it('数値以外の配列は拒否する', () => {
    const json = JSON.parse(JSON.stringify(trainingSettingsToJson(defaultTrainingSettings())))
    json.loss = { cross_entropy: { class_weights: ['a'] } }
    expect(trainingSettingsJsonSchema.safeParse(json).success).toBe(false)
  })
})
