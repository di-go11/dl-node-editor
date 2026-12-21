/**
 * 順伝播の計算精度。training.proto の FloatPrecision に対応する。
 *
 * bf16 は混合精度(autocast)で、重みと optimizer の状態は fp32 のまま、計算と中間出力だけを bf16 にする。
 * 中間出力のメモリがおよそ半分になるが、結果は fp32 とわずかに変わるので、run ごとに選んで記録する。
 * 再開でも変えてよい(重みと optimizer の状態は fp32 で保存されるため)。
 *
 * bf16 を使えるかはデバイスによる(CPU は不可、CUDA は compute capability 8.0 以上)。
 * 判定は C++ が行い、capabilities の bf16Supported として届く。フロントはそれを見るだけにする。
 */
export type FloatPrecision = 'fp32' | 'bf16'

export const FLOAT_PRECISIONS = {
  fp32: {
    label: 'fp32(既定)',
    description: 'すべて fp32 で計算する。',
  },
  bf16: {
    label: 'bf16 混合精度',
    description: 'メモリが約半分になり、多くの場合速くなります。結果は fp32 とわずかに変わります。',
  },
} as const satisfies Record<
  FloatPrecision,
  { readonly label: string; readonly description: string }
>

export const DEFAULT_FLOAT_PRECISION: FloatPrecision = 'fp32'

export function isFloatPrecision(value: string): value is FloatPrecision {
  return value === 'fp32' || value === 'bf16'
}
