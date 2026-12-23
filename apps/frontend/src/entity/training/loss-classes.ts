import type { LossKind } from './loss'

/**
 * 損失のクラスごとの値(docs/issues/2026-12-23/損失のクラスごとの重みと除外.md)。
 *
 * 背景が画素の大半を占めるデータでは、背景を当てるだけで損失がほぼ下がりきり、物体のクラスを学ばない。
 * その寄与を下げるために、損失の種類ごとにクラスごとの値を持つ。
 *
 *   CrossEntropy … classWeights(クラスごとの重み。平均は Σ w·loss / Σ w)
 *   Dice / Combo … excludedClasses(Dice の平均から外すクラス ID)
 *   Focal        … classAlpha(クラスごとの α。入れたときは全体の α を使わない)
 *
 * 損失の設定(LossConfig)はスカラーのパラメータの袋(variant)なので、配列は別に持つ。
 * 種類を切り替えても値を残し、JSON にするときに選んだ種類のものだけを書く(lossClassValuesToJson)。
 * 添字(classWeights / classAlpha)と値(excludedClasses)はクラス ID で、
 * クラスの数え方はサーバー(C++)が決める(GET /datasets/{dataset_id}/classes)。
 */
export type LossClassSettings = {
  /** CrossEntropy のクラスごとの重み。null なら使わない(重みを付けない) */
  readonly classWeights: readonly number[] | null
  /** Dice / Combo の平均から外すクラス ID。空なら外さない */
  readonly excludedClasses: readonly number[]
  /** Focal のクラスごとの α。null なら使わない(全体の α を使う) */
  readonly classAlpha: readonly number[] | null
}

export function defaultLossClassSettings(): LossClassSettings {
  return { classWeights: null, excludedClasses: [], classAlpha: null }
}

/** 損失の種類ごとに、どのクラスごとの値を使うか。JSON のキー名(proto のフィールド名)で表す */
export type LossClassField = 'class_weights' | 'excluded_classes' | 'class_alpha'

// as const で種類ごとのキーを型に残す(src/api/training-shape.contract.test.ts が契約と比べる)
export const LOSS_CLASS_FIELD = {
  cross_entropy: 'class_weights',
  mse: null,
  dice: 'excluded_classes',
  focal: 'class_alpha',
  combo: 'excluded_classes',
  boundary: null,
} as const satisfies Readonly<Record<LossKind, LossClassField | null>>

/** 重み・α の既定値(「使う」にしたときに全クラスへ入れる値) */
export const DEFAULT_CLASS_WEIGHT = 1
export const DEFAULT_CLASS_ALPHA = 0.25

/**
 * 選んだ損失の種類で使う値を、proto の JSON のキー → 配列にする。
 * 使わない(null・空)ときは空のオブジェクト(キーを書かない = 使わない)
 */
export function lossClassValuesToJson(
  kind: LossKind,
  settings: LossClassSettings,
): Partial<Record<LossClassField, number[]>> {
  switch (LOSS_CLASS_FIELD[kind]) {
    case 'class_weights':
      return settings.classWeights === null || settings.classWeights.length === 0
        ? {}
        : { class_weights: [...settings.classWeights] }
    case 'excluded_classes':
      return settings.excludedClasses.length === 0
        ? {}
        : { excluded_classes: [...settings.excludedClasses] }
    case 'class_alpha':
      return settings.classAlpha === null || settings.classAlpha.length === 0
        ? {}
        : { class_alpha: [...settings.classAlpha] }
    case null:
      return {}
  }
}

/** lossClassValuesToJson の逆。JSON に書いてない値は既定(使わない)にする */
export function lossClassSettingsFromJson(
  values: Partial<Record<LossClassField, readonly number[]>>,
): LossClassSettings {
  const weights = values.class_weights
  const alpha = values.class_alpha
  return {
    classWeights: weights === undefined || weights.length === 0 ? null : [...weights],
    excludedClasses: [...(values.excluded_classes ?? [])],
    classAlpha: alpha === undefined || alpha.length === 0 ? null : [...alpha],
  }
}

/** JSON のキーが、クラスごとの値のキーか */
export function isLossClassField(key: string): key is LossClassField {
  return key === 'class_weights' || key === 'excluded_classes' || key === 'class_alpha'
}
