import type { ModelGraph } from '../../model-graph/model-graph'
import { fromProtoJson, toProtoJson } from '../../model-graph/proto-json/convert'
import type { DataSpec } from '../data-spec'
import { ANNOTATION_TYPES, IMAGE_TASK_TYPES } from '../data-spec'
import type { FloatPrecision } from '../float-precision'
import { DEFAULT_FLOAT_PRECISION } from '../float-precision'
import type { LossConfig } from '../loss'
import { LOSS_TYPES } from '../loss'
import type { LossClassField, LossClassSettings } from '../loss-classes'
import { isLossClassField, lossClassSettingsFromJson, lossClassValuesToJson } from '../loss-classes'
import type { LrSchedulerSettings, LrUpdateInterval } from '../lr-scheduler'
import { defaultLrScheduler, LR_SCHEDULER_TYPES } from '../lr-scheduler'
import { OPTIMIZER_TYPES } from '../optimizer'
import type { SnapshotPolicy, SnapshotPrecision, SnapshotSettings } from '../snapshot'
import { defaultSnapshotSettings } from '../snapshot'
import type { TrainingSettings } from '../training-settings'
import type { Variant, VariantCatalog } from '../variant'
import { isVariantKind } from '../variant'

import type {
  DataSpecJson,
  FloatPrecisionJson,
  LrSchedulerJson,
  LossJson,
  LrUpdateIntervalJson,
  SnapshotJson,
  StartTrainingRequestJson,
  TrainingSettingsJson,
  VariantJson,
} from './schema'

/**
 * 学習設定の、JSON 表記 ⇄ エンティティの型 の双方向変換。
 *
 * 入力側(*FromJson)には **schema.ts のスキーマを通した値を渡すこと。**
 * 1a の model-graph/proto-json/convert.ts と同じく、検証済みを前提にしているので、
 * 形が崩れていれば例外になる(プログラムの誤りとして扱う)。外部入力はまず safeParse する。
 *
 * 出力側(*ToJson)のキーの並びは、proto のフィールド番号順にしている。
 * JSON のキーの順序に意味はないが、test_segnet_dag.json と並べて目で比べやすくなる。
 */

// ------------------------------------------------------------
// バリアント(oneof)
// ------------------------------------------------------------

function variantFromJson<K extends string>(
  catalog: VariantCatalog<K>,
  json: VariantJson,
): Variant<K> {
  const entries = Object.entries(json)
  const entry = entries[0]
  if (entries.length !== 1 || entry === undefined) {
    throw new Error('oneof は種類をちょうど 1 つだけ持つ必要があります')
  }
  const [kind, params] = entry
  if (!isVariantKind(catalog, kind)) {
    throw new Error(`知らない種類です: ${kind}`)
  }
  return { kind, params: { ...params } }
}

function variantToJson(variant: Variant): VariantJson {
  // 種類名をキーにしたオブジェクト 1 つにする(proto の oneof の JSON 表記)
  return { [variant.kind]: { ...variant.params } }
}

// ------------------------------------------------------------
// data_spec
// ------------------------------------------------------------

function dataSpecFromJson(json: DataSpecJson): DataSpec {
  const image = json.image
  return {
    kind: 'image',
    annotation: variantFromJson(ANNOTATION_TYPES, image.annotation),
    inputWidth: image.input_width,
    inputHeight: image.input_height,
    task: variantFromJson(IMAGE_TASK_TYPES, image.task_specs),
  }
}

function dataSpecToJson(spec: DataSpec): DataSpecJson {
  // DataSpec の種類が増えたら、ここの switch が網羅性の検査で知らせてくれる
  switch (spec.kind) {
    case 'image':
      return {
        image: {
          annotation: variantToJson(spec.annotation),
          input_width: spec.inputWidth,
          input_height: spec.inputHeight,
          task_specs: variantToJson(spec.task),
        },
      }
  }
}

// ------------------------------------------------------------
// 学習率スケジューラ
// ------------------------------------------------------------

const UPDATE_INTERVAL_TO_JSON: Readonly<Record<LrUpdateInterval, LrUpdateIntervalJson>> = {
  per_batch: 'LEARNING_RATE_UPDATE_INTERVAL_PER_BATCH',
  per_epoch: 'LEARNING_RATE_UPDATE_INTERVAL_PER_EPOCH',
}

function lrSchedulerFromJson(json: LrSchedulerJson | undefined): LrSchedulerSettings {
  // この機能より前の保存ファイル・C++ の設定ファイルには項目がない。スケジューラなしとして読む
  if (json === undefined) return defaultLrScheduler()
  return {
    scheduler: variantFromJson(LR_SCHEDULER_TYPES, json.scheduler),
    updateInterval:
      json.update_interval === 'LEARNING_RATE_UPDATE_INTERVAL_PER_EPOCH'
        ? 'per_epoch'
        : 'per_batch',
    warmupEpochs: json.warmup_epochs,
  }
}

function lrSchedulerToJson(settings: LrSchedulerSettings): LrSchedulerJson {
  return {
    scheduler: variantToJson(settings.scheduler),
    update_interval: UPDATE_INTERVAL_TO_JSON[settings.updateInterval],
    warmup_epochs: settings.warmupEpochs,
  }
}

// ------------------------------------------------------------
// 計算精度
// ------------------------------------------------------------

const FLOAT_PRECISION_TO_JSON: Readonly<Record<FloatPrecision, FloatPrecisionJson>> = {
  fp32: 'FLOAT_PRECISION_FP32',
  bf16: 'FLOAT_PRECISION_BF16',
}

function floatPrecisionFromJson(json: FloatPrecisionJson | undefined): FloatPrecision {
  // この機能より前の保存ファイル・C++ の設定ファイルには項目がない。fp32 として読む
  if (json === undefined) return DEFAULT_FLOAT_PRECISION
  return json === 'FLOAT_PRECISION_BF16' ? 'bf16' : 'fp32'
}

// ------------------------------------------------------------
// スナップショット
// ------------------------------------------------------------

const SNAPSHOT_POLICY_TO_JSON: Readonly<Record<SnapshotPolicy, SnapshotJson['policy']>> = {
  fixed: 'SNAPSHOT_POLICY_FIXED',
  none: 'SNAPSHOT_POLICY_NONE',
  fixed_and_best: 'SNAPSHOT_POLICY_FIXED_AND_BEST',
}

const SNAPSHOT_PRECISION_TO_JSON: Readonly<Record<SnapshotPrecision, SnapshotJson['precision']>> = {
  fp32: 'SNAPSHOT_PRECISION_FP32',
  fp16: 'SNAPSHOT_PRECISION_FP16',
}

function snapshotFromJson(json: SnapshotJson | undefined): SnapshotSettings {
  // この機能より前の保存ファイル・C++ の設定ファイルには項目がない。既定として読む
  if (json === undefined) return defaultSnapshotSettings()
  return {
    policy:
      json.policy === 'SNAPSHOT_POLICY_NONE'
        ? 'none'
        : json.policy === 'SNAPSHOT_POLICY_FIXED_AND_BEST'
          ? 'fixed_and_best'
          : 'fixed',
    precision: json.precision === 'SNAPSHOT_PRECISION_FP16' ? 'fp16' : 'fp32',
    bestMinInterval: json.best_min_interval,
  }
}

export function snapshotToJson(settings: SnapshotSettings): SnapshotJson {
  return {
    policy: SNAPSHOT_POLICY_TO_JSON[settings.policy],
    precision: SNAPSHOT_PRECISION_TO_JSON[settings.precision],
    best_min_interval: settings.bestMinInterval,
  }
}

// ------------------------------------------------------------
// loss(スカラーのパラメータ + クラスごとの値の配列)
// ------------------------------------------------------------

/**
 * loss の JSON を、スカラーのパラメータ(LossConfig)とクラスごとの値(LossClassSettings)に分ける。
 * 配列はクラスごとの値のキー(class_weights など)にだけある前提(それ以外の配列は読み捨てる)
 */
function lossFromJson(json: LossJson): { loss: LossConfig; lossClasses: LossClassSettings } {
  const [kind, bag] = Object.entries(json)[0] ?? []
  if (kind === undefined || bag === undefined) {
    throw new Error('oneof は種類をちょうど 1 つだけ持つ必要があります')
  }
  const params: Record<string, number | string | boolean> = {}
  const classValues: Partial<Record<LossClassField, readonly number[]>> = {}
  for (const [name, value] of Object.entries(bag)) {
    if (Array.isArray(value)) {
      if (isLossClassField(name)) classValues[name] = value
    } else {
      params[name] = value
    }
  }
  return {
    loss: variantFromJson(LOSS_TYPES, { [kind]: params }),
    lossClasses: lossClassSettingsFromJson(classValues),
  }
}

/** lossFromJson の逆。クラスごとの値は、選んだ種類で使うものだけを、使うときだけ書く */
function lossToJson(loss: LossConfig, lossClasses: LossClassSettings): LossJson {
  return { [loss.kind]: { ...loss.params, ...lossClassValuesToJson(loss.kind, lossClasses) } }
}

// ------------------------------------------------------------
// 学習設定
// ------------------------------------------------------------

export function trainingSettingsFromJson(json: TrainingSettingsJson): TrainingSettings {
  return {
    modelName: json.model_name,
    optimizer: variantFromJson(OPTIMIZER_TYPES, json.optimizer),
    ...lossFromJson(json.loss),
    epoch: json.epoch,
    batch: json.batch,
    // C++ の設定ファイルには dataset_id がない(パスは読み捨てている)ので、未選択から始める
    datasetId: json.dataset_id ?? '',
    device: json.device,
    dataSpec: dataSpecFromJson(json.data_spec),
    saveLastEvery: json.save_last_every,
    // resume_from は読み捨てる。学習設定画面は新規学習専用で、再開は学習再開画面で
    // 学習済みのモデルを選んで行う(再開元の checkpoint はサーバーが決める)
    // seed のキーがない = 乱数を固定しない。{ "value": 0 } は「0 に固定する」で別の意味
    seed: json.seed === undefined ? null : json.seed.value,
    lrScheduler: lrSchedulerFromJson(json.lr_scheduler),
    floatPrecision: floatPrecisionFromJson(json.float_precision),
    snapshot: snapshotFromJson(json.snapshot),
  }
}

export function trainingSettingsToJson(settings: TrainingSettings): TrainingSettingsJson {
  const json: TrainingSettingsJson = {
    model_name: settings.modelName,
    optimizer: variantToJson(settings.optimizer),
    loss: lossToJson(settings.loss, settings.lossClasses),
    epoch: settings.epoch,
    batch: settings.batch,
    dataset_id: settings.datasetId,
    device: settings.device,
    data_spec: dataSpecToJson(settings.dataSpec),
    save_last_every: settings.saveLastEvery,
    // C++ の設定ファイル・保存ファイルの形にそろえるため、キーは残して常に空(再開しない)にする
    resume_from: '',
    // none も省かずに書く(保存ファイルを開いたときに、スケジューラなしを選んでいたと分かるように)
    lr_scheduler: lrSchedulerToJson(settings.lrScheduler),
    // fp32 も省かずに書く(保存ファイルを開いたときに、どちらを選んでいたか分かるように)
    float_precision: FLOAT_PRECISION_TO_JSON[settings.floatPrecision],
    // 既定も省かずに書く(保存ファイルを開いたときに、どれを選んでいたか分かるように)
    snapshot: snapshotToJson(settings.snapshot),
  }
  // 固定しないときは、キーごと省く(契約の Seed の説明のとおり)。
  // { "seed": null } にすると、Rust 側で「null の Seed」という余計な場合が増える。
  return settings.seed === null ? json : { ...json, seed: { value: settings.seed } }
}

/**
 * 学習開始のリクエスト全体を組み立てる。
 *
 * モデル構造(エディタの状態)と学習設定(学習設定画面の状態)は別々に持ち、
 * 合わせるのは送る直前のここだけにする。
 */
export function toStartTrainingRequestJson(
  graph: ModelGraph,
  settings: TrainingSettings,
): StartTrainingRequestJson {
  const { model_name, ...rest } = trainingSettingsToJson(settings)
  // proto のフィールド番号順(model_name = 1, model_graph = 2, ...)に並べる
  return { model_name, model_graph: toProtoJson(graph), ...rest }
}

/** 学習開始のリクエスト(test_segnet_dag.json の形)を、モデル構造と学習設定に分ける */
export function fromStartTrainingRequestJson(json: StartTrainingRequestJson): {
  readonly graph: ModelGraph
  readonly settings: TrainingSettings
} {
  const { model_graph, ...settingsJson } = json
  return {
    graph: fromProtoJson(model_graph),
    settings: trainingSettingsFromJson(settingsJson),
  }
}
