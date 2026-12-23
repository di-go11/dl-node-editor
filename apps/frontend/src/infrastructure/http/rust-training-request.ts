import { z } from 'zod'

import type { NodeSpecJson } from '../../entity/model-graph/proto-json/schema'
import {
  trainingSettingsFromJson,
  trainingSettingsToJson,
} from '../../entity/training/proto-json/convert'
import type {
  FloatPrecisionJson,
  LrSchedulerJson,
  SnapshotJson,
  StartTrainingRequestJson,
  LossJson,
  VariantJson,
} from '../../entity/training/proto-json/schema'
import { trainingSettingsJsonSchema } from '../../entity/training/proto-json/schema'
import type { TrainingSettings } from '../../entity/training/training-settings'

/**
 * 学習開始リクエストの、Rust の HTTP API 向けの形(スキーマと変換)。
 *
 * ## なぜエンティティ層の proto-json と別に持つのか
 *
 * proto-json は C++ の設定ファイルと保存ファイルの形であり、種類の選択は
 * `{ "adam": { ... } }`、enum は `ACTIVATION_TYPE_RELU` と書く。一方 Rust の DTO は
 * `{ "type": "adam", ... }`、`relu` と書く。Rust の形は HTTP でしか現れないので、
 * capabilities の応答と同じ基準で infrastructure 層に置く。
 *
 * ## 変換の結果をスキーマに通す理由
 *
 * proto-json のパラメータは「名前 → 値」の袋で、型からは中身が分からない。そこで変換の後に
 * このスキーマで確かめる。Rust に対応する値がないもの(`*_UNSPECIFIED` や object_detection)は、
 * 送って 422 を受け取る前に、ここで理由つきの失敗になる。
 *
 * 生成型(src/api/schema.d.ts)とのキーの一致は src/api/*.contract.test.ts で検査している。
 */

const integer = z.number().int()
const nonNegativeInteger = integer.nonnegative()

const windowParams = { kernel_size: integer, stride: integer, padding: integer }

const attentionParams = {
  embed_dim: integer,
  num_heads: integer,
  dropout: z.number(),
  bias: z.boolean(),
}

export const rustNodeSpecSchema = z.discriminatedUnion('type', [
  z.object({
    type: z.literal('conv2d'),
    in_channels: integer,
    out_channels: integer,
    kernel_size: integer,
    stride: integer,
    padding: integer,
    dilation: integer,
  }),
  z.object({
    type: z.literal('pooling2d'),
    pooling_type: z.enum(['max', 'average']),
    ...windowParams,
  }),
  z.object({
    type: z.literal('batch_norm'),
    num_features: integer,
    eps: z.number(),
    momentum: z.number(),
  }),
  z.object({
    type: z.literal('linear'),
    in_features: integer,
    out_features: integer,
    bias: z.boolean(),
  }),
  z.object({
    type: z.literal('activation'),
    activation_type: z.enum(['relu', 'sigmoid', 'softmax', 'tanh', 'gelu']),
    dim: integer,
  }),
  z.object({ type: z.literal('indexed_pooling'), ...windowParams }),
  z.object({ type: z.literal('unpooling'), ...windowParams }),
  z.object({
    type: z.literal('upsample'),
    upsample_mode: z.enum(['nearest', 'bilinear']),
    scale_factor: integer,
  }),
  z.object({ type: z.literal('add'), alpha: z.number() }),
  z.object({ type: z.literal('concat') }),
  z.object({
    type: z.literal('patch_embedding'),
    in_channels: integer,
    embed_dim: integer,
    patch_size: integer,
  }),
  z.object({ type: z.literal('tokens_to_feature_map'), height: integer, width: integer }),
  z.object({
    type: z.literal('positional_encoding'),
    encoding_type: z.enum(['learned', 'sinusoidal']),
    num_tokens: integer,
    embed_dim: integer,
  }),
  z.object({ type: z.literal('layer_norm'), num_features: integer, eps: z.number() }),
  z.object({ type: z.literal('self_attention'), ...attentionParams }),
  z.object({ type: z.literal('multi_head_attention'), ...attentionParams }),
  z.object({
    type: z.literal('transformer_encoder_layer'),
    embed_dim: integer,
    num_heads: integer,
    feedforward_dim: integer,
    dropout: z.number(),
    activation_type: z.enum(['relu', 'gelu']),
    norm_first: z.boolean(),
  }),
])

export const rustPortRefSchema = z.object({
  node_id: z.string(),
  port: z.string(),
})

export const rustNodeInputSchema = z.object({
  port: z.string(),
  // null はグラフ入力(画像)を意味する
  source: rustPortRefSchema.nullable(),
})

export const rustNodeSchema = z.object({
  id: z.string(),
  spec: rustNodeSpecSchema,
  inputs: z.array(rustNodeInputSchema),
})

export const rustModelGraphSchema = z.object({
  nodes: z.array(rustNodeSchema),
  outputs: z.array(rustPortRefSchema),
})

const rustOptimizerSchema = z.discriminatedUnion('type', [
  z.object({
    type: z.literal('adam'),
    learning_rate: z.number(),
    weight_decay: z.number(),
    beta1: z.number(),
    beta2: z.number(),
    eps: z.number(),
  }),
  z.object({
    type: z.literal('adam_w'),
    learning_rate: z.number(),
    weight_decay: z.number(),
    beta1: z.number(),
    beta2: z.number(),
  }),
  z.object({
    type: z.literal('sgd'),
    learning_rate: z.number(),
    weight_decay: z.number(),
    momentum: z.number(),
    nesterov: z.boolean(),
  }),
])

// クラスごとの値(class_weights / excluded_classes / class_alpha)は省略できる(省略 = 使わない)
const classIds = z.array(nonNegativeInteger).optional()
const rustLossSchema = z.discriminatedUnion('type', [
  z.object({ type: z.literal('cross_entropy'), class_weights: z.array(z.number()).optional() }),
  z.object({ type: z.literal('mse') }),
  z.object({ type: z.literal('dice'), excluded_classes: classIds }),
  z.object({
    type: z.literal('focal'),
    gamma: z.number(),
    alpha: z.number(),
    class_alpha: z.array(z.number()).optional(),
  }),
  z.object({ type: z.literal('combo'), alpha: z.number(), excluded_classes: classIds }),
  z.object({ type: z.literal('boundary') }),
])

export const rustDataSpecSchema = z.object({
  type: z.literal('image'),
  input_width: nonNegativeInteger,
  input_height: nonNegativeInteger,
  image_task_spec: z.discriminatedUnion('type', [
    z.object({
      type: z.literal('segmentation'),
      ignore_index: nonNegativeInteger,
      ignore_color_enabled: z.boolean(),
      ignore_color_r: nonNegativeInteger,
      ignore_color_g: nonNegativeInteger,
      ignore_color_b: nonNegativeInteger,
    }),
    z.object({ type: z.literal('classification') }),
  ]),
  image_annotation_config: z.discriminatedUnion('type', [
    z.object({ type: z.literal('pascal_voc'), include_difficult: z.boolean() }),
    z.object({ type: z.literal('original') }),
  ]),
})

// 学習率スケジューラ。種類を type に入れ、パラメータと update_interval・warmup_epochs を同じ階層に並べる
const rustLrSchedulerCommon = {
  update_interval: z.enum(['per_batch', 'per_epoch']),
  warmup_epochs: nonNegativeInteger,
}

export const rustLrSchedulerSchema = z.discriminatedUnion('type', [
  z.object({ type: z.literal('none'), ...rustLrSchedulerCommon }),
  z.object({ type: z.literal('poly'), power: z.number(), ...rustLrSchedulerCommon }),
  z.object({ type: z.literal('cosine'), min_lr: z.number(), ...rustLrSchedulerCommon }),
  z.object({
    type: z.literal('step'),
    step_size: integer,
    gamma: z.number(),
    ...rustLrSchedulerCommon,
  }),
])

export type RustLrScheduler = z.infer<typeof rustLrSchedulerSchema>

export const rustStartTrainingRequestSchema = z.object({
  model_name: z.string(),
  model_graph: rustModelGraphSchema,
  optimizer: rustOptimizerSchema,
  loss: rustLossSchema,
  epoch: nonNegativeInteger,
  batch: nonNegativeInteger,
  // 登録済みデータセットの ID。未選択(空文字)では送らない(サーバーも 422 を返す)
  dataset_id: z.string().min(1),
  device: z.string(),
  data_spec: rustDataSpecSchema,
  save_last_every: nonNegativeInteger,
  seed: nonNegativeInteger.nullable().optional(),
  // 契約では省略できる(省略 = none)。画面からは常に送る。保存済みの設定の応答には必ずある
  lr_scheduler: rustLrSchedulerSchema.optional(),
  // 契約では省略できる(省略 = fp32)。画面からは常に送る。保存済みの設定の応答には必ずある
  float_precision: z.enum(['fp32', 'bf16']).optional(),
  // 契約では省略できる(省略 = fixed / fp32 / 5)。画面からは常に送る。保存済みの設定の応答には必ずある
  snapshot: z
    .object({
      policy: z.enum(['fixed', 'none', 'fixed_and_best']),
      precision: z.enum(['fp32', 'fp16']),
      best_min_interval: nonNegativeInteger,
    })
    .optional(),
})

export type RustNodeSpec = z.infer<typeof rustNodeSpecSchema>
export type RustPortRef = z.infer<typeof rustPortRefSchema>
export type RustNodeInput = z.infer<typeof rustNodeInputSchema>
export type RustNode = z.infer<typeof rustNodeSchema>
export type RustModelGraph = z.infer<typeof rustModelGraphSchema>
export type RustDataSpec = z.infer<typeof rustDataSpecSchema>
export type RustStartTrainingRequest = z.infer<typeof rustStartTrainingRequestSchema>

/** パラメータ名 → proto の enum 名の接頭辞。残りを小文字にすると Rust の値になる */
const ENUM_PREFIXES: Readonly<Record<string, string>> = {
  activation_type: 'ACTIVATION_TYPE_',
  pooling_type: 'POOLING_TYPE_',
  upsample_mode: 'UPSAMPLE_MODE_',
  encoding_type: 'POSITIONAL_ENCODING_TYPE_',
}

/** `{ "種類": { ...パラメータ } }` を `{ "type": "種類", ...パラメータ }` にする */
function tagged(json: VariantJson | LossJson): Record<string, unknown> {
  const [type, params] = Object.entries(json)[0] ?? []
  return { type, ...params }
}

/** proto-json の学習率スケジューラ(種類は scheduler の下)を、Rust の形(種類も同じ階層)にする */
function toRustLrScheduler(json: LrSchedulerJson): Record<string, unknown> {
  return {
    ...tagged(json.scheduler),
    update_interval:
      json.update_interval === 'LEARNING_RATE_UPDATE_INTERVAL_PER_EPOCH'
        ? 'per_epoch'
        : 'per_batch',
    warmup_epochs: json.warmup_epochs,
  }
}

/** proto-json の計算精度(FLOAT_PRECISION_BF16)を、Rust の形(bf16)にする */
function toRustFloatPrecision(json: FloatPrecisionJson): 'fp32' | 'bf16' {
  return json === 'FLOAT_PRECISION_BF16' ? 'bf16' : 'fp32'
}

type RustSnapshot = NonNullable<RustStartTrainingRequest['snapshot']>

/** proto-json のスナップショットの設定(SNAPSHOT_POLICY_FIXED など)を、Rust の形(fixed など)にする */
function toRustSnapshot(json: SnapshotJson): RustSnapshot {
  return {
    policy:
      json.policy === 'SNAPSHOT_POLICY_NONE'
        ? 'none'
        : json.policy === 'SNAPSHOT_POLICY_FIXED_AND_BEST'
          ? 'fixed_and_best'
          : 'fixed',
    precision: json.precision === 'SNAPSHOT_PRECISION_FP16' ? 'fp16' : 'fp32',
    best_min_interval: json.best_min_interval,
  }
}

/** Rust の形のスナップショットの設定を、proto-json の形に戻す(toRustSnapshot の逆) */
function fromRustSnapshot(json: RustSnapshot): SnapshotJson {
  return {
    policy:
      json.policy === 'none'
        ? 'SNAPSHOT_POLICY_NONE'
        : json.policy === 'fixed_and_best'
          ? 'SNAPSHOT_POLICY_FIXED_AND_BEST'
          : 'SNAPSHOT_POLICY_FIXED',
    precision: json.precision === 'fp16' ? 'SNAPSHOT_PRECISION_FP16' : 'SNAPSHOT_PRECISION_FP32',
    best_min_interval: json.best_min_interval,
  }
}

/** スキーマを通す前の、層の種類とパラメータの変換(enum の名前も短くする) */
export function toRustNodeSpec(spec: NodeSpecJson): Record<string, unknown> {
  return Object.fromEntries(
    Object.entries(tagged(spec)).map(([key, value]) => {
      const prefix = ENUM_PREFIXES[key]
      return prefix !== undefined && typeof value === 'string' && value.startsWith(prefix)
        ? [key, value.slice(prefix.length).toLowerCase()]
        : [key, value]
    }),
  )
}

export type RustRequestConversion =
  | { readonly ok: true; readonly value: RustStartTrainingRequest }
  | { readonly ok: false; readonly message: string }

/** proto-json の学習開始リクエストを、Rust の HTTP API が受け取る形にする */
export function toRustStartTrainingRequest(json: StartTrainingRequestJson): RustRequestConversion {
  const { annotation, task_specs, input_width, input_height } = json.data_spec.image
  const parsed = rustStartTrainingRequestSchema.safeParse({
    model_name: json.model_name,
    model_graph: {
      nodes: json.model_graph.nodes.map((node) => ({
        id: node.id,
        spec: toRustNodeSpec(node.spec),
        inputs: node.inputs.map((input) => ({
          port: input.port,
          // proto-json は常に {} で書き出すが、読み込んだ JSON の "" も同じくグラフ入力である
          source:
            input.source.node_id === undefined || input.source.node_id === ''
              ? null
              : { node_id: input.source.node_id, port: input.source.port ?? '' },
        })),
      })),
      outputs: json.model_graph.outputs,
    },
    optimizer: tagged(json.optimizer),
    loss: tagged(json.loss),
    epoch: json.epoch,
    batch: json.batch,
    dataset_id: json.dataset_id,
    device: json.device,
    data_spec: {
      type: 'image',
      input_width,
      input_height,
      image_task_spec: tagged(task_specs),
      image_annotation_config: tagged(annotation),
    },
    save_last_every: json.save_last_every,
    // 固定しないときは、キーごと省く
    ...(json.seed === undefined ? {} : { seed: json.seed.value }),
    ...(json.lr_scheduler === undefined
      ? {}
      : { lr_scheduler: toRustLrScheduler(json.lr_scheduler) }),
    ...(json.float_precision === undefined
      ? {}
      : { float_precision: toRustFloatPrecision(json.float_precision) }),
    ...(json.snapshot === undefined ? {} : { snapshot: toRustSnapshot(json.snapshot) }),
  })
  if (parsed.success) return { ok: true, value: parsed.data }
  const first = parsed.error.issues[0]
  const where = first === undefined ? '' : first.path.join('.')
  return { ok: false, message: `学習開始のリクエストを作れませんでした(${where})。` }
}

// ------------------------------------------------------------
// 学習再開(/models 以下)
// ------------------------------------------------------------

/**
 * 学習再開のリクエスト(POST /models/{model_id}/resume)。再開時に変えてよい項目だけを持つ。
 * 固定項目(model_name / model_graph / data_spec / seed / データセット)はサーバーが前回の設定を使うので送らない。
 */
export const rustResumeTrainingRequestSchema = rustStartTrainingRequestSchema.pick({
  optimizer: true,
  loss: true,
  epoch: true,
  batch: true,
  device: true,
  save_last_every: true,
  float_precision: true,
  snapshot: true,
})

export type RustResumeTrainingRequest = z.infer<typeof rustResumeTrainingRequestSchema>

export type RustResumeRequestConversion =
  | { readonly ok: true; readonly value: RustResumeTrainingRequest }
  | { readonly ok: false; readonly message: string }

/** 学習設定から、再開で変えてよい項目だけを Rust の HTTP API の形にする */
export function toRustResumeTrainingRequest(
  settings: TrainingSettings,
): RustResumeRequestConversion {
  const json = trainingSettingsToJson(settings)
  const parsed = rustResumeTrainingRequestSchema.safeParse({
    optimizer: tagged(json.optimizer),
    loss: tagged(json.loss),
    epoch: json.epoch,
    batch: json.batch,
    device: json.device,
    save_last_every: json.save_last_every,
    // trainingSettingsToJson は常に書くので、ここでは省かれない
    ...(json.float_precision === undefined
      ? {}
      : { float_precision: toRustFloatPrecision(json.float_precision) }),
    ...(json.snapshot === undefined ? {} : { snapshot: toRustSnapshot(json.snapshot) }),
  })
  if (parsed.success) return { ok: true, value: parsed.data }
  const first = parsed.error.issues[0]
  const where = first === undefined ? '' : first.path.join('.')
  return { ok: false, message: `学習再開のリクエストを作れませんでした(${where})。` }
}

/**
 * 学習設定の取得(GET /models/{model_id}/config)の応答。学習開始のリクエストと同じ形に model_id が付く。
 * モデル構造は再開画面で使わない(サーバーが保存済みの構造で再開する)ので、検証もしない。
 * データセットは応答に含まれない(サーバーはパスを返さない。再開ではデータセットを変えられない)。
 */
export const rustModelConfigSchema = rustStartTrainingRequestSchema.omit({
  model_graph: true,
  dataset_id: true,
})

export type RustModelConfig = z.infer<typeof rustModelConfigSchema>

export type RustConfigConversion =
  | { readonly ok: true; readonly value: TrainingSettings }
  | { readonly ok: false; readonly message: string }

/**
 * `{ "type": "種類", ...パラメータ }` を `{ "種類": { ...パラメータ } }` に戻す(tagged の逆)。
 * 形は直後に trainingSettingsJsonSchema で確かめるので、ここでは型を付けない
 */
function untagged(json: Readonly<{ type: string }>): Record<string, unknown> {
  const { type, ...params } = json
  return { [type]: params }
}

/** Rust の形の学習率スケジューラを、proto-json の形(種類は scheduler の下)に戻す(toRustLrScheduler の逆) */
function fromRustLrScheduler(json: RustLrScheduler): Record<string, unknown> {
  const { update_interval, warmup_epochs, ...variant } = json
  return {
    scheduler: untagged(variant),
    update_interval:
      update_interval === 'per_epoch'
        ? 'LEARNING_RATE_UPDATE_INTERVAL_PER_EPOCH'
        : 'LEARNING_RATE_UPDATE_INTERVAL_PER_BATCH',
    warmup_epochs,
  }
}

/** Rust の形の学習設定を、学習設定の型にする(proto-json を通して、カタログにない種類を弾く) */
export function fromRustModelConfig(json: RustModelConfig): RustConfigConversion {
  const parsed = trainingSettingsJsonSchema.safeParse({
    model_name: json.model_name,
    optimizer: untagged(json.optimizer),
    loss: untagged(json.loss),
    epoch: json.epoch,
    batch: json.batch,
    // データセットは応答にないので、学習設定では未選択(再開画面では使わない)
    device: json.device,
    data_spec: {
      image: {
        annotation: untagged(json.data_spec.image_annotation_config),
        input_width: json.data_spec.input_width,
        input_height: json.data_spec.input_height,
        task_specs: untagged(json.data_spec.image_task_spec),
      },
    },
    save_last_every: json.save_last_every,
    resume_from: '',
    // null(固定しない)は、proto-json ではキーごと省く
    ...(json.seed === null || json.seed === undefined ? {} : { seed: { value: json.seed } }),
    // 古いサーバーの応答には項目がない。省けば none として読む
    ...(json.lr_scheduler === undefined
      ? {}
      : { lr_scheduler: fromRustLrScheduler(json.lr_scheduler) }),
    // 古いサーバーの応答には項目がない。省けば fp32 として読む
    ...(json.float_precision === undefined
      ? {}
      : {
          float_precision:
            json.float_precision === 'bf16' ? 'FLOAT_PRECISION_BF16' : 'FLOAT_PRECISION_FP32',
        }),
    // 古いサーバーの応答には項目がない。省けば既定として読む
    ...(json.snapshot === undefined ? {} : { snapshot: fromRustSnapshot(json.snapshot) }),
  })
  if (parsed.success) return { ok: true, value: trainingSettingsFromJson(parsed.data) }
  const first = parsed.error.issues[0]
  const where = first === undefined ? '' : first.path.join('.')
  return { ok: false, message: `サーバーの学習設定を読めませんでした(${where})。` }
}
