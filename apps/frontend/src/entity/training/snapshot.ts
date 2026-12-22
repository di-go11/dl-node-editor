import type { IntParamDef } from '../param/param-def'

/**
 * 重みのスナップショットの保存の設定。training.proto の SnapshotConfig に対応する。
 * docs/issues/2026-12-16/層ごとの勾配ノルムと重みのノルムの記録.md の (D)。
 *
 * スナップショットは best / last の checkpoint とは別に、決まったエポックの重み(optimizer の状態は含まない)を残す。
 * 後から特徴マップを計算したり、seed をまたいで同じエポックの重みを比べたりするのに使う。
 * 再開でも変えてよい。
 */
export type SnapshotPolicy = 'fixed' | 'none' | 'fixed_and_best'
export type SnapshotPrecision = 'fp32' | 'fp16'

export type SnapshotSettings = {
  readonly policy: SnapshotPolicy
  readonly precision: SnapshotPrecision
  /** fixed_and_best のとき、best の保存の最小の間隔(エポック)。0 なら間引かない */
  readonly bestMinInterval: number
}

export const SNAPSHOT_POLICIES = {
  fixed: {
    label: '固定のエポック(既定)',
    description:
      '初期の重み(エポック 0)、2 の累乗のエポック(1, 2, 4, 8, …)、最終エポックと、学習でいちばん良かったエポックを保存します。seed や条件をまたいで同じエポックを比べられます。',
  },
  none: {
    label: '保存しない',
    description: 'best / last の重みだけを残します。',
  },
  fixed_and_best: {
    label: '固定のエポック + best',
    description:
      '固定のエポックに加えて、best が更新されたエポックも保存します(前の best の保存から間隔が短ければ保存しません。ただし学習でいちばん良かったエポックは必ず残します)。',
  },
} as const satisfies Record<
  SnapshotPolicy,
  { readonly label: string; readonly description: string }
>

export const SNAPSHOT_PRECISIONS = {
  fp32: { label: 'fp32(既定)', description: '学習中の重みをそのまま保存します。' },
  fp16: {
    label: 'fp16',
    description: 'ファイルが約半分になります。初期の重み(エポック 0)は常に fp32 で保存します。',
  },
} as const satisfies Record<
  SnapshotPrecision,
  { readonly label: string; readonly description: string }
>

export const DEFAULT_SNAPSHOT_BEST_MIN_INTERVAL = 5

/** best の保存の最小の間隔の制約(検証と入力欄の両方がここを読む) */
export const SNAPSHOT_BEST_MIN_INTERVAL_DEF = {
  kind: 'int',
  label: 'best の保存の最小の間隔(エポック)',
  default: DEFAULT_SNAPSHOT_BEST_MIN_INTERVAL,
  min: 0,
  help: '前に best を保存したエポックから、この数より近いエポックでは保存しない。0 なら更新のたびに保存する。',
} as const satisfies IntParamDef

export function defaultSnapshotSettings(): SnapshotSettings {
  return { policy: 'fixed', precision: 'fp32', bestMinInterval: DEFAULT_SNAPSHOT_BEST_MIN_INTERVAL }
}

export function isSnapshotPolicy(value: string): value is SnapshotPolicy {
  return value === 'fixed' || value === 'none' || value === 'fixed_and_best'
}

export function isSnapshotPrecision(value: string): value is SnapshotPrecision {
  return value === 'fp32' || value === 'fp16'
}
