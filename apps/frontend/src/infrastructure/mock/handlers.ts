import { HttpResponse, http } from 'msw'

import type { components } from '../../api/schema'
import { ANNOTATION_TYPES } from '../../entity/training/data-spec'
import { API_BASE_PATH } from '../http/api-client'
import type { RustStartTrainingRequest } from '../http/rust-training-request'
import {
  rustResumeTrainingRequestSchema,
  rustStartTrainingRequestSchema,
} from '../http/rust-training-request'

/**
 * MSW(Mock Service Worker)のリクエストハンドラ - モック API(指示書 6.3)。
 *
 * MSW は、ブラウザでは Service Worker、Node(テスト)ではリクエストの横取りによって、
 * fetch が実際にネットワークへ出る手前で応答を差し込む。アプリのコードから見ると
 * 本物の API と区別がつかないので、本物につなぎ替えるときにアプリ側を変えずに済む。
 * 同じハンドラをブラウザ(browser.ts)とテスト(server.ts)の両方で使う。
 *
 * 応答には生成型(components['schemas'])で型を付けている。モックが契約からずれると
 * tsc が教えてくれるので、「モックでは動くのに本物では動かない」を防げる。
 *
 * ## リクエストも検証する
 *
 * 受け取った JSON は、Rust の DTO と同じ形の Zod スキーマで確かめ、形が違えば
 * 本物と同じく 422 を返す。モックが何でも受け付けると、送る JSON の誤りに
 * 本物につないだ瞬間まで気づけないためである。
 * 学習開始の dataset_id が登録済みのデータセット(datasets)になければ、本物と同じく 422 を返す。
 *
 * ## 進捗(SSE)
 *
 * 一定の間隔でエポックを進め、loss が少しずつ下がるイベントを流し、最後に completed を送る。
 * モデル名を mock-fail にして学習を始めると、途中で failed になる(失敗の表示の確認用)。
 */

type Schemas = components['schemas']

/** モックが返す既定のデバイス一覧(CPU と GPU 1 枚) */
export const MOCK_CAPABILITIES: Schemas['CapabilitiesResponse'] = {
  devices: [
    { id: 'cpu', name: 'cpu', bf16_supported: false },
    { id: 'cuda:0', name: 'cuda:0', bf16_supported: true },
  ],
}

/** モックのクラス名(本物は C++ が数える)。pascal_voc は VOC の 21 クラス */
export const MOCK_VOC_CLASSES: readonly string[] = [
  'background',
  'aeroplane',
  'bicycle',
  'bird',
  'boat',
  'bottle',
  'bus',
  'car',
  'cat',
  'chair',
  'cow',
  'diningtable',
  'dog',
  'horse',
  'motorbike',
  'person',
  'pottedplant',
  'sheep',
  'sofa',
  'train',
  'tvmonitor',
]

/** モックのクラス名。original は labelmap.txt の行の順(ブロッコリーのデータセットを真似る) */
export const MOCK_ORIGINAL_CLASSES: readonly string[] = [
  'background',
  'bloccolli',
  'catted_bloccolli',
]

/** モックに最初から登録されているデータセット(本物の GET /datasets と同じく、パスは持たない) */
export const MOCK_DATASETS: readonly Schemas['DatasetSummary'][] = [
  {
    dataset_id: 'mock-dataset-voc2012',
    dataset_name: 'VOC2012',
    dataset_type: 'pascal_voc',
    created_at: '2026-09-01T00:00:00Z',
  },
  {
    dataset_id: 'mock-dataset-voc-small',
    dataset_name: 'VOC2012 (小さい版)',
    dataset_type: 'pascal_voc',
    created_at: '2026-11-01T00:00:00Z',
  },
]

export type MockOptions = {
  /**
   * ベース URL。ブラウザでは相対パス(既定値)、テストでは絶対 URL を渡す
   * (Node には「今のページ」がないため、相対パスを解決できない)。
   */
  readonly baseUrl?: string
  readonly capabilities?: Schemas['CapabilitiesResponse']
  /** true なら、学習が実行中のときと同じく、学習開始に 409 を返す */
  readonly alreadyRunning?: boolean
  /**
   * すでに使われているモデル名。整合性チェック(/trainings/validate)はこの名前に 409 を返す。
   * モックで学習を始めたモデル名も、本物の DB と同じく使用済みになる
   */
  readonly usedModelNames?: readonly string[]
  /** 進捗のイベントの間隔(ミリ秒) */
  readonly progressIntervalMs?: number
  /** 学習が完了するまでのエポック数 */
  readonly epochs?: number
  /**
   * 起動した時点で一覧に載っている学習済みモデル(古い順)。既定は空で、学習を始めたモデルだけが載る。
   * ブラウザのモックでは MOCK_TRAINED_MODELS を渡し、一覧の表示をすぐ確かめられるようにする
   */
  readonly initialModels?: readonly MockTrainedModel[]
  /** 登録済みのデータセット。既定は MOCK_DATASETS。学習開始の dataset_id はこの中から選ぶ */
  readonly datasets?: readonly Schemas['DatasetSummary'][]
}

/** このモデル名で学習を始めると、途中で失敗する */
const FAILING_MODEL_NAME = 'mock-fail'

type MockJob = {
  readonly failing: boolean
  stopRequested: boolean
  /** 進捗に載せる層ごとの状態とスナップショットを、送られた設定(グラフ・スナップショットの設定)から作る */
  readonly config: RustStartTrainingRequest
}

/**
 * モックが持つ学習済みモデル(学習済みモデルの画面用)。本物の DB と同じく、学習を始めると一覧に載る。
 * モックで始めた学習は必ず最後まで進んだものとみなし、完了エポック数は学習の epoch にする。
 * 初期データ(MOCK_TRAINED_MODELS)では、失敗・停止・再開できない などの状態も持たせる。
 */
export type MockTrainedModel = {
  readonly modelId: string
  readonly createdAt: string
  readonly config: RustStartTrainingRequest
  readonly completedEpochs: number
  readonly lastRun: Schemas['LastRunSummary']
  /** false なら、本物と同じく /models/{model_id}/config が 409 を返す(モデル構造のない古いモデル) */
  readonly resumable: boolean
}

/** 初期データの学習設定。モデル構造は一覧と設定の画面では使わないので空にしている */
function seedConfig(
  overrides: Partial<RustStartTrainingRequest> & Pick<RustStartTrainingRequest, 'model_name'>,
): RustStartTrainingRequest {
  return {
    model_graph: { nodes: [], outputs: [] },
    optimizer: {
      type: 'adam',
      learning_rate: 0.001,
      weight_decay: 0,
      beta1: 0.9,
      beta2: 0.999,
      eps: 1e-8,
    },
    loss: { type: 'cross_entropy' },
    epoch: 50,
    batch: 8,
    dataset_id: 'mock-dataset-voc2012',
    device: 'cuda:0',
    data_spec: {
      type: 'image',
      input_width: 256,
      input_height: 256,
      image_task_spec: {
        type: 'segmentation',
        ignore_index: 255,
        ignore_color_enabled: true,
        ignore_color_r: 224,
        ignore_color_g: 224,
        ignore_color_b: 192,
      },
      image_annotation_config: { type: 'pascal_voc', include_difficult: false },
    },
    save_last_every: 1,
    seed: null,
    ...overrides,
  }
}

/**
 * ブラウザのモックで最初から一覧に載せる学習済みモデル(古い順)。
 * 一覧の表示の分かれ目(状態 5 種のうち idle 以外・失敗の理由・タスク 2 種・再開できない)を一通り含む
 */
export const MOCK_TRAINED_MODELS: readonly MockTrainedModel[] = [
  {
    modelId: 'mock-seed-legacy',
    createdAt: '2026-09-01T02:00:00Z',
    config: seedConfig({ model_name: 'legacy-fcn', epoch: 20 }),
    completedEpochs: 20,
    lastRun: {
      status: 'completed',
      started_at: '2026-09-01T02:00:00Z',
      finished_at: '2026-09-01T05:12:00Z',
    },
    resumable: false,
  },
  {
    modelId: 'mock-seed-classifier',
    createdAt: '2026-10-10T01:00:00Z',
    config: seedConfig({
      model_name: 'resnet-voc-cls',
      optimizer: {
        type: 'sgd',
        learning_rate: 0.01,
        weight_decay: 0.0001,
        momentum: 0.9,
        nesterov: true,
      },
      epoch: 30,
      batch: 32,
      data_spec: {
        type: 'image',
        input_width: 224,
        input_height: 224,
        image_task_spec: { type: 'classification' },
        image_annotation_config: { type: 'pascal_voc', include_difficult: false },
      },
      seed: 42,
    }),
    completedEpochs: 30,
    lastRun: {
      status: 'completed',
      started_at: '2026-10-10T01:00:00Z',
      finished_at: '2026-10-10T09:30:00Z',
    },
    resumable: true,
  },
  {
    modelId: 'mock-seed-oom',
    createdAt: '2026-11-01T03:00:00Z',
    config: seedConfig({ model_name: 'segnet-voc-512', batch: 32 }),
    completedEpochs: 3,
    lastRun: {
      status: 'failed',
      reason: 'CUDA out of memory',
      started_at: '2026-11-01T03:00:00Z',
      finished_at: '2026-11-01T03:40:00Z',
    },
    resumable: true,
  },
  {
    modelId: 'mock-seed-stopped',
    createdAt: '2026-11-10T00:00:00Z',
    config: seedConfig({ model_name: 'segnet-voc', loss: { type: 'dice' } }),
    completedEpochs: 12,
    lastRun: {
      status: 'stopped',
      started_at: '2026-11-12T00:00:00Z',
      finished_at: '2026-11-12T02:24:00Z',
    },
    resumable: true,
  },
  {
    modelId: 'mock-seed-running',
    createdAt: '2026-11-14T00:00:00Z',
    config: seedConfig({ model_name: 'segnet-voc-long', epoch: 100 }),
    completedEpochs: 7,
    lastRun: { status: 'running', started_at: '2026-11-14T00:00:00Z', finished_at: null },
    resumable: true,
  },
]

/** モックの中で書き換える学習済みモデル(学習の開始・再開で更新する) */
type MockModel = {
  config: RustStartTrainingRequest
  createdAt: string
  completedEpochs: number
  lastRun: Schemas['LastRunSummary']
  resumable: boolean
}

/** 層ごとの記録を作るノード(パラメータを持つ層)。グラフが空の初期データでは、小さい Conv + BN の列を仮に使う */
type MockParameterNode = {
  readonly id: string
  readonly type: string
  readonly channels: number
  readonly names: readonly string[]
}

function mockParameterNodes(config: RustStartTrainingRequest): readonly MockParameterNode[] {
  const nodes = config.model_graph.nodes.flatMap((node): MockParameterNode[] => {
    const spec = node.spec
    if (spec.type === 'conv2d') {
      return [
        { id: node.id, type: spec.type, channels: spec.out_channels, names: ['weight', 'bias'] },
      ]
    }
    if (spec.type === 'batch_norm') {
      return [
        {
          id: node.id,
          type: spec.type,
          channels: spec.num_features,
          names: ['weight', 'bias', 'running_mean', 'running_var'],
        },
      ]
    }
    if (spec.type === 'linear') {
      return [
        { id: node.id, type: spec.type, channels: spec.out_features, names: ['weight', 'bias'] },
      ]
    }
    return []
  })
  if (nodes.length > 0) return nodes
  return Array.from({ length: 4 }, (_, i) => [
    { id: `conv_${i + 1}`, type: 'conv2d', channels: 32, names: ['weight', 'bias'] },
    {
      id: `bn_${i + 1}`,
      type: 'batch_norm',
      channels: 32,
      names: ['weight', 'bias', 'running_mean', 'running_var'],
    },
  ]).flat()
}

/** epoch(1 始まり)の、ノードごとの値。入力側ほど勾配が小さい(勾配消失)ように見せる */
function mockLayerStats(
  nodes: readonly MockParameterNode[],
  epoch: number,
): Schemas['LayerEpochStats'][] {
  return nodes.map((node, depth) => {
    const scale = 10 ** ((depth - nodes.length) / 3)
    return {
      node_id: node.id,
      grad_norm_mean: scale / Math.sqrt(epoch),
      grad_norm_max: (3 * scale) / Math.sqrt(epoch),
      weight_norm: 5 + depth + (epoch - 1) * 0.05,
      update_ratio: (1e-3 * scale * 10) / epoch,
      nonfinite_batches: 0,
      distance_from_init: 0.02 * Math.sqrt(epoch) * (depth + 1),
      cosine_to_init: 1 - 0.01 * Math.sqrt(epoch) * (depth + 1),
      distance_from_previous: epoch === 1 ? null : 0.01 / epoch,
    }
  })
}

/** 進捗に載せる層ごとの状態(モデル全体の勾配ノルムは、ノードの値の二乗和の平方根) */
function mockProgressStats(
  config: RustStartTrainingRequest,
  epoch: number,
): Schemas['ProgressModelStats'] {
  const layers = mockLayerStats(mockParameterNodes(config), epoch)
  return {
    layers,
    grad_norm_mean: Math.hypot(...layers.map((l) => l.grad_norm_mean ?? 0)),
    grad_norm_max: Math.hypot(...layers.map((l) => l.grad_norm_max ?? 0)),
  }
}

/** fixed で保存されるエポック: 0、2 の累乗、最終 */
function fixedSnapshotEpochs(completedEpochs: number): ReadonlySet<number> {
  const epochs = new Set([0])
  for (let e = 1; e <= completedEpochs; e *= 2) epochs.add(e)
  if (completedEpochs > 0) epochs.add(completedEpochs)
  return epochs
}

/**
 * 設定どおりに保存したとみなすスナップショット(エポックの順)。本物の学習エンジンと同じ規則で決める:
 *   - best を更新したエポックを保存したら is_best を付け、best の保存として数える(固定のエポックと重なったときも)
 *   - fixed_and_best は、前の best の保存から best_min_interval 未満の best を保存しない
 *   - 保存しなかった best が学習の最後の best なら、学習の終わりに保存する
 *   - 初期の重み(0)は is_init だけ(is_fixed は付かない)
 * モックの loss は毎エポック下がるので、毎エポック best が更新される。
 * 大きさは fp32 で 120 MB、fp16 で半分(初期の重みは常に fp32)
 */
function mockSnapshots(
  config: RustStartTrainingRequest,
  completedEpochs: number,
): Schemas['WeightSnapshot'][] {
  const policy = config.snapshot?.policy ?? 'fixed'
  if (policy === 'none') return []
  const precision = config.snapshot?.precision ?? 'fp32'
  const interval = config.snapshot?.best_min_interval ?? 5
  const fixed = fixedSnapshotEpochs(completedEpochs)
  const saved = new Map<number, { isFixed: boolean; isBest: boolean }>([
    [0, { isFixed: false, isBest: false }],
  ])
  let lastBestSaved: number | null = null
  let held: number | null = null
  for (let e = 1; e <= completedEpochs; e += 1) {
    const isFixed = fixed.has(e)
    const bestReason =
      policy === 'fixed_and_best' && (lastBestSaved === null || e - lastBestSaved >= interval)
    if (isFixed || bestReason) {
      saved.set(e, { isFixed, isBest: true })
      lastBestSaved = e
      held = null
    } else {
      held = e
    }
  }
  if (held !== null) saved.set(held, { isFixed: false, isBest: true })
  return [...saved.entries()]
    .sort(([a], [b]) => a - b)
    .map(([epoch, reasons]) => {
      const snapshotPrecision = epoch === 0 ? 'fp32' : precision
      return {
        epoch,
        is_init: epoch === 0,
        is_fixed: reasons.isFixed,
        is_best: reasons.isBest,
        precision: snapshotPrecision,
        bytes: snapshotPrecision === 'fp16' ? 60_000_000 : 120_000_000,
      }
    })
}

/** ノード ID から決まる 0〜1 の値(モックの地形の形をノードごとに変える) */
function mockNodeFactor(nodeId: string | null): number {
  if (nodeId === null) return 1
  let hash = 0
  for (const ch of nodeId) hash = (hash * 31 + ch.charCodeAt(0)) % 1000
  return hash / 1000
}

/**
 * 最適化軌跡のモック。中心(最後のスナップショット)へ向かって、らせんを描きながら近づく。
 * ノードごとに広がりを変える(深いノードほど大きく動いたように見せる)
 */
function mockTrajectoryPoints(
  epochs: readonly number[],
  centerEpoch: number,
  nodeId: string | null,
): Schemas['TrajectoryPoint'][] {
  const scale = nodeId === null ? 8 : 1 + 4 * mockNodeFactor(nodeId)
  const last = Math.max(1, ...epochs)
  const at = (epoch: number) => {
    const remaining = 1 - epoch / last
    const angle = 3 * remaining
    return {
      x: -scale * remaining ** 1.5 * Math.cos(angle),
      y: scale * 0.4 * remaining * Math.sin(angle),
      z: scale * 0.15 * remaining * Math.sin(2 * angle),
    }
  }
  const center = at(centerEpoch)
  return epochs.map((epoch) => {
    const p = at(epoch)
    return { epoch, x: p.x - center.x, y: p.y - center.y, z: p.z - center.z }
  })
}

/**
 * 損失ランドスケープのモック。中心の近くに谷があり、方向 1 にゆるく、方向 2 に急な斜面(ノードごとに急さが違う。
 * 平らなノードは「動かしても loss が変わらない」ように見える)
 */
function mockLandscape(
  trajectory: readonly Schemas['TrajectoryPoint'][],
  nodeId: string | null,
  gridSize: number,
  rangeScale: number,
): Pick<Schemas['LossLandscapeResponse'], 'xs' | 'ys' | 'losses' | 'grad_x' | 'grad_y'> {
  const halfX = rangeScale * Math.max(1e-3, ...trajectory.map((p) => Math.abs(p.x)))
  const halfY = rangeScale * Math.max(1e-3, ...trajectory.map((p) => Math.abs(p.y)))
  const axis = (half: number) =>
    Array.from({ length: gridSize }, (_, i) => -half + (2 * half * i) / (gridSize - 1))
  const xs = axis(halfX)
  const ys = axis(halfY)
  const sharpness = nodeId === null ? 1 : 0.02 + 2 * mockNodeFactor(nodeId) ** 2
  const ax = (0.3 * sharpness) / halfX ** 2
  const ay = (2 * sharpness) / halfY ** 2
  const loss = (x: number, y: number) => 0.2 + ax * (x - 0.1 * halfX) ** 2 + ay * y ** 2
  return {
    xs,
    ys,
    losses: ys.map((y) => xs.map((x) => loss(x, y))),
    grad_x: ys.map(() => xs.map((x) => -2 * ax * (x - 0.1 * halfX))),
    grad_y: ys.map((y) => xs.map(() => -2 * ay * y)),
  }
}

/** モックで始めた学習の run。必ず最後まで進んだものとみなす */
function completedRunFromNow(): Schemas['LastRunSummary'] {
  return { status: 'completed', started_at: new Date().toISOString(), finished_at: null }
}

/** 学習の経過を模した進捗の 1 件。epoch 0 はまだ何も終わっていない状態である */
function mockProcess(epoch: number, status: Schemas['TrainingStatus']): Schemas['TrainingProcess'] {
  const loss = 1 / (epoch + 1)
  return {
    epoch,
    train_loss: loss,
    val_loss: loss * 1.1,
    status,
    metrics:
      epoch === 0
        ? null
        : {
            type: 'segmentation',
            pixel_accuracy: 1 - loss / 2,
            miou: 1 - loss,
            fw_iou: 1 - loss / 2,
            mean_class_accuracy: 1 - loss,
            per_class_iou: [1 - loss / 2, 1 - loss],
            // 学習が進むほど対角(正しく予測した画素)が増えて見える
            confusion_matrix: [
              [Math.round(9000 * (1 - loss / 2)), Math.round(9000 * (loss / 2))],
              [Math.round(1000 * loss), Math.round(1000 * (1 - loss))],
            ],
          },
    epoch_elapsed_ms: epoch === 0 ? 0 : 1000,
    total_elapsed_ms: epoch * 1000,
    // 本物と同じく、まだ 1 エポックも終わっていなければ null。学習率は step のように 1 桁ずつ下がって見える
    learning_rate: epoch === 0 ? null : 1e-3 * 0.1 ** Math.floor((epoch - 1) / 2),
    // 層ごとの状態とスナップショットは、学習の設定が要るので progressStream で足す
    model_stats: null,
    snapshots: [],
  }
}

/**
 * 進捗に層ごとの状態と、そのエポックの後に保存したスナップショットを足す。
 * 本物と同じく、初期の重み(エポック 0)のスナップショットは最初のエポックの進捗と一緒に届く
 */
function withStats(
  job: MockJob,
  process: Schemas['TrainingProcess'],
  totalEpochs: number,
): Schemas['TrainingProcess'] {
  if (process.epoch === 0) return process
  return {
    ...process,
    model_stats: mockProgressStats(job.config, process.epoch),
    snapshots: mockSnapshots(job.config, totalEpochs).filter(
      (s) => s.epoch === process.epoch || (process.epoch === 1 && s.epoch === 0),
    ),
  }
}

/** 次のイベントを決める。status が終端なら、それが最後のイベントになる */
function nextMockProcess(job: MockJob, epoch: number, epochs: number): Schemas['TrainingProcess'] {
  if (job.stopRequested) return mockProcess(epoch, 'stopped')
  if (job.failing && epoch + 1 >= 2) {
    return { ...mockProcess(epoch, 'failed'), reason: 'CUDA out of memory' }
  }
  return mockProcess(epoch + 1, epoch + 1 >= epochs ? 'completed' : 'running')
}

/** 進捗を SSE の本文として流す。接続が切られたら止める */
function progressStream(job: MockJob, epochs: number, intervalMs: number) {
  const encoder = new TextEncoder()
  const encode = (process: Schemas['TrainingProcess']) =>
    encoder.encode(`event: progress\ndata: ${JSON.stringify(process)}\n\n`)
  let timer: ReturnType<typeof setInterval> | undefined

  return new ReadableStream<Uint8Array>({
    start(controller) {
      let current = mockProcess(0, 'running')
      controller.enqueue(encode(current))
      timer = setInterval(() => {
        current = nextMockProcess(job, current.epoch, epochs)
        controller.enqueue(encode(withStats(job, current, epochs)))
        if (current.status !== 'running') {
          clearInterval(timer)
          controller.close()
        }
      }, intervalMs)
    },
    cancel() {
      clearInterval(timer)
    },
  })
}

export function createHandlers(options: MockOptions = {}) {
  const base = options.baseUrl ?? API_BASE_PATH
  const capabilities = options.capabilities ?? MOCK_CAPABILITIES
  // アップロードで増えるので、モックの中で書き換える一覧にする
  const datasets: Schemas['DatasetSummary'][] = [...(options.datasets ?? MOCK_DATASETS)]
  let datasetCount = 0
  const epochs = options.epochs ?? 5
  const intervalMs = options.progressIntervalMs ?? 1000
  const jobs = new Map<string, MockJob>()
  const usedModelNames = new Set(options.usedModelNames ?? [])
  // Map は入れた順を保つ。古い順に入れておき、一覧では逆順(最近学習したものが先)にする
  const models = new Map<string, MockModel>(
    (options.initialModels ?? []).map(({ modelId, ...model }) => [modelId, { ...model }]),
  )
  for (const model of models.values()) usedModelNames.add(model.config.model_name)
  let jobCount = 0
  let modelCount = 0
  // スナップショットを消したモデル(消した後は空の一覧を返す)
  const removedSnapshots = new Set<string>()

  /** 解析の対象を、スナップショットとノードの一覧から決める。決められなければ 409 の本文 */
  const analysisTargetOf = (
    model: MockModel,
    modelId: string,
    nodeIdParam: string | null,
    centerEpochParam: string | null,
  ):
    | {
        epochs: number[]
        centerEpoch: number
        nodeId: string | null
        parameterCount: number
      }
    | { error: Schemas['WeightAnalysisError'] } => {
    const epochs = removedSnapshots.has(modelId)
      ? []
      : mockSnapshots(model.config, model.completedEpochs).map((s) => s.epoch)
    if (epochs.length === 0) {
      return {
        error: {
          error: 'analysis_unavailable',
          message: 'このモデルには重みのスナップショットがありません',
        },
      }
    }
    const centerEpoch = centerEpochParam === null ? (epochs.at(-1) ?? 0) : Number(centerEpochParam)
    if (!epochs.includes(centerEpoch)) {
      return {
        error: {
          error: 'analysis_unavailable',
          message: `エポック ${centerEpoch} のスナップショットはありません`,
        },
      }
    }
    const nodes = mockParameterNodes(model.config)
    const nodeId = nodeIdParam === null || nodeIdParam === '' ? null : nodeIdParam
    const node = nodeId === null ? undefined : nodes.find((n) => n.id === nodeId)
    if (nodeId !== null && node === undefined) {
      return {
        error: {
          error: 'analysis_unavailable',
          message: `ノード ${nodeId} は学習するパラメータを持っていません`,
        },
      }
    }
    const parameterCount =
      node === undefined
        ? nodes.reduce((sum, n) => sum + n.channels * 9 * n.channels, 0)
        : node.channels * 9 * node.channels
    return { epochs, centerEpoch, nodeId, parameterCount }
  }

  /** 学習ジョブを 1 つ作る(新規学習と再開で共通) */
  const createJob = (failing: boolean, config: RustStartTrainingRequest): string => {
    jobCount += 1
    const jobId = `mock-job-${jobCount}`
    jobs.set(jobId, { failing, stopRequested: false, config })
    return jobId
  }

  return [
    http.get(`${base}/capabilities`, () => HttpResponse.json(capabilities)),

    http.get(`${base}/datasets`, () => {
      const response: Schemas['DatasetSummariesResponse'] = { datasets: [...datasets] }
      return HttpResponse.json(response)
    }),

    // データセットのクラス名。pascal_voc は VOC の 21 クラス、original はブロッコリーの 3 クラスを真似る
    http.get(`${base}/datasets/:datasetId/classes`, ({ params, request }) => {
      const annotation = new URL(request.url).searchParams.get('annotation')
      if (annotation !== 'pascal_voc' && annotation !== 'original') {
        return HttpResponse.json({ error: 'invalid_request' }, { status: 422 })
      }
      if (!datasets.some((dataset) => dataset.dataset_id === params['datasetId'])) {
        return HttpResponse.json({ error: 'dataset_not_found' }, { status: 404 })
      }
      const response: Schemas['DatasetClassesResponse'] = {
        classes: [...(annotation === 'pascal_voc' ? MOCK_VOC_CLASSES : MOCK_ORIGINAL_CLASSES)],
      }
      return HttpResponse.json(response)
    }),

    http.post(`${base}/datasets/upload`, async ({ request }) => {
      // 本物と同じく、file・name・type のどれかが欠けている・空なら 400(本文なし)
      const form = await request.formData().catch(() => null)
      const file = form?.get('file')
      const name = form?.get('name')
      const type = form?.get('type')
      if (
        !(file instanceof Blob) ||
        typeof name !== 'string' ||
        typeof type !== 'string' ||
        name.trim() === '' ||
        type.trim() === ''
      ) {
        return new HttpResponse(null, { status: 400 })
      }
      // 本物と同じく、知らない形式も 400
      if (!(type in ANNOTATION_TYPES)) return new HttpResponse(null, { status: 400 })
      // 解凍はしないので、フォルダ構成の確認(422)は真似しない。登録だけを真似て、一覧に載せる
      datasetCount += 1
      datasets.push({
        dataset_id: `mock-dataset-uploaded-${datasetCount}`,
        dataset_name: name,
        dataset_type: type,
        created_at: new Date().toISOString(),
      })
      return new HttpResponse(null, { status: 201 })
    }),

    http.post(`${base}/trainings/validate`, async ({ request }) => {
      const parsed = rustStartTrainingRequestSchema.safeParse(await request.json())
      if (!parsed.success) return new HttpResponse(null, { status: 422 })
      // 本物と同じく、整合性チェックでも登録されていないデータセットは原因のコード付きの 422 にする
      if (!datasets.some((dataset) => dataset.dataset_id === parsed.data.dataset_id)) {
        return HttpResponse.json({ error: 'dataset_not_found' }, { status: 422 })
      }
      if (usedModelNames.has(parsed.data.model_name)) return new HttpResponse(null, { status: 409 })
      return new HttpResponse(null, { status: 204 })
    }),

    http.post(`${base}/trainings`, async ({ request }) => {
      if (options.alreadyRunning === true) return new HttpResponse(null, { status: 409 })
      const parsed = rustStartTrainingRequestSchema.safeParse(await request.json())
      if (!parsed.success) return new HttpResponse(null, { status: 422 })
      // 本物と同じく、登録されていないデータセットは原因のコード付きの 422 にする
      if (!datasets.some((dataset) => dataset.dataset_id === parsed.data.dataset_id)) {
        return HttpResponse.json({ error: 'dataset_not_found' }, { status: 422 })
      }
      usedModelNames.add(parsed.data.model_name)
      const response: Schemas['StartTrainingResponse'] = {
        job_id: createJob(parsed.data.model_name === FAILING_MODEL_NAME, parsed.data),
      }
      modelCount += 1
      const run = completedRunFromNow()
      models.set(`mock-model-${modelCount}`, {
        config: parsed.data,
        createdAt: run.started_at,
        completedEpochs: parsed.data.epoch,
        lastRun: run,
        resumable: true,
      })
      return HttpResponse.json(response)
    }),

    http.get(`${base}/models`, () => {
      const response: Schemas['ModelSummariesResponse'] = {
        // 最近学習したモデルが先(本物と同じ並び)
        models: [...models.entries()].reverse().map(([modelId, model]) => ({
          model_id: modelId,
          model_name: model.config.model_name,
          created_at: model.createdAt,
          task_type: model.config.data_spec.image_task_spec.type,
          last_run: model.lastRun,
          completed_epochs: model.completedEpochs,
          resumable: model.resumable,
        })),
      }
      return HttpResponse.json(response)
    }),

    // 本物と同じく、学習中かは判定しない(GUI が削除ボタンを押せないようにする)。消した名前はまた使える
    http.delete<{ modelId: string }>(`${base}/models/:modelId`, ({ params }) => {
      const model = models.get(params.modelId)
      if (model === undefined) return new HttpResponse(null, { status: 404 })
      models.delete(params.modelId)
      usedModelNames.delete(model.config.model_name)
      return new HttpResponse(null, { status: 204 })
    }),

    http.get<{ modelId: string }>(`${base}/models/:modelId/config`, ({ params }) => {
      const model = models.get(params.modelId)
      if (model === undefined) return new HttpResponse(null, { status: 404 })
      // モデル構造のない古いモデルは、本物と同じく設定を返せない
      if (!model.resumable) return new HttpResponse(null, { status: 409 })
      // 本物と同じく、データセットは返さず、seed を固定していなくても null で返す
      const { dataset_id: _datasetId, ...config } = model.config
      const response: Schemas['ModelTrainingConfig'] = {
        model_id: params.modelId,
        ...config,
        seed: config.seed ?? null,
        // 本物と同じく、保存済みの設定には必ず返す(学習開始で省略されていれば none)
        lr_scheduler: config.lr_scheduler ?? {
          type: 'none',
          update_interval: 'per_batch',
          warmup_epochs: 0,
        },
        // 本物と同じく、保存済みの設定には必ず返す(学習開始で省略されていれば fp32)
        float_precision: config.float_precision ?? 'fp32',
        // 本物と同じく、保存済みの設定には必ず返す(学習開始で省略されていれば既定)
        snapshot: config.snapshot ?? { policy: 'fixed', precision: 'fp32', best_min_interval: 5 },
      }
      return HttpResponse.json(response)
    }),

    // 学習の記録。モックの学習は必ず最後まで進んだものとみなし、完了エポック数ぶんの記録を作る
    http.get<{ modelId: string }>(`${base}/models/:modelId/history`, ({ params }) => {
      const model = models.get(params.modelId)
      if (model === undefined) return new HttpResponse(null, { status: 404 })
      const jobId = `${params.modelId}-run-1`
      const baseLr = model.config.optimizer.learning_rate
      const response: Schemas['ModelHistory'] = {
        model_id: params.modelId,
        model_name: model.config.model_name,
        runs: [
          {
            job_id: jobId,
            ...model.lastRun,
            float_precision: model.config.float_precision ?? 'fp32',
          },
        ],
        epochs: Array.from({ length: model.completedEpochs }, (_, i) => {
          const process = mockProcess(i + 1, 'running')
          return {
            job_id: jobId,
            epoch: process.epoch,
            train_loss: process.train_loss,
            val_loss: process.val_loss,
            // 学習率は poly(power 1)で下がっていくように見せる
            learning_rate: baseLr * (1 - i / Math.max(model.completedEpochs, 1)),
            epoch_elapsed_ms: process.epoch_elapsed_ms,
            metrics: process.metrics,
            // 勾配ノルムは学習が進むと小さくなるように見せる
            grad_norm_mean: 2 / Math.sqrt(i + 1),
            grad_norm_max: 5 / Math.sqrt(i + 1),
          }
        }),
      }
      return HttpResponse.json(response)
    }),

    // 層ごとの学習の状態。パラメータを持つノードについて、入力側ほど勾配が小さい(勾配消失)ように見せる
    http.get<{ modelId: string }>(`${base}/models/:modelId/layer-stats`, ({ params }) => {
      const model = models.get(params.modelId)
      if (model === undefined) return new HttpResponse(null, { status: 404 })
      const nodes = mockParameterNodes(model.config)
      const response: Schemas['LayerStatsResponse'] = {
        epochs: Array.from({ length: model.completedEpochs }, (_, i) => ({
          epoch: i + 1,
          layers: mockLayerStats(nodes, i + 1),
        })),
      }
      return HttpResponse.json(response)
    }),

    http.get<{ modelId: string }>(
      `${base}/models/:modelId/parameter-stats`,
      ({ params, request }) => {
        const model = models.get(params.modelId)
        if (model === undefined) return new HttpResponse(null, { status: 404 })
        const nodeId = new URL(request.url).searchParams.get('node_id')
        const nodes = mockParameterNodes(model.config).filter(
          (node) => nodeId === null || node.id === nodeId,
        )
        const response: Schemas['ParameterStatsResponse'] = {
          epochs: Array.from({ length: model.completedEpochs }, (_, i) => ({
            epoch: i + 1,
            parameters: nodes.flatMap((node) =>
              node.names.map((name, k) => ({
                node_id: node.id,
                name,
                is_buffer: name.startsWith('running_'),
                shape: [node.channels],
                numel: node.channels,
                l2_norm: 3 + k + i * 0.02,
                mean: 0.01 * k,
                std: 0.1 + 0.001 * i,
                min: -0.5 - 0.01 * i,
                max: 0.5 + 0.01 * i,
                near_zero_ratio: 0.01 + 0.002 * i,
                histogram: Array.from({ length: 32 }, (_, b) =>
                  Math.round(100 * Math.exp(-(((b - 15.5) / (6 + i * 0.1)) ** 2))),
                ),
              })),
            ),
          })),
        }
        return HttpResponse.json(response)
      },
    ),

    http.get<{ modelId: string }>(
      `${base}/models/:modelId/channel-vectors`,
      ({ params, request }) => {
        const model = models.get(params.modelId)
        if (model === undefined) return new HttpResponse(null, { status: 404 })
        const nodeId = new URL(request.url).searchParams.get('node_id')
        if (nodeId === null) return new HttpResponse(null, { status: 400 })
        const nodes = mockParameterNodes(model.config).filter((node) => node.id === nodeId)
        const response: Schemas['ChannelVectorsResponse'] = {
          epochs: Array.from({ length: model.completedEpochs }, (_, i) => ({
            epoch: i + 1,
            channels: nodes.flatMap((node) =>
              node.names.map((name) => ({
                node_id: node.id,
                name,
                is_buffer: name.startsWith('running_'),
                reduction: node.type === 'batch_norm' ? ('values' as const) : ('out_norm' as const),
                // 一部のチャネルが学習とともに 0 に近づく(使われなくなる)ように見せる
                values: Array.from({ length: node.channels }, (_, c) =>
                  c % 7 === 0 ? 1 / (i + 1) : 1 + 0.1 * Math.sin(c + i * 0.3),
                ),
              })),
            ),
          })),
        }
        return HttpResponse.json(response)
      },
    ),

    http.get<{ modelId: string }>(`${base}/models/:modelId/snapshots`, ({ params }) => {
      const model = models.get(params.modelId)
      if (model === undefined) return new HttpResponse(null, { status: 404 })
      const snapshots = removedSnapshots.has(params.modelId)
        ? []
        : mockSnapshots(model.config, model.completedEpochs)
      const response: Schemas['WeightSnapshotsResponse'] = {
        snapshots,
        total_bytes: snapshots.reduce((sum, s) => sum + s.bytes, 0),
      }
      return HttpResponse.json(response)
    }),

    http.delete<{ modelId: string }>(`${base}/models/:modelId/snapshots`, ({ params }) => {
      if (!models.has(params.modelId)) return new HttpResponse(null, { status: 404 })
      removedSnapshots.add(params.modelId)
      return new HttpResponse(null, { status: 204 })
    }),

    // 最適化軌跡と損失ランドスケープ。スナップショットのエポックを使う(本物と同じく、なければ 409)
    http.get<{ modelId: string }>(
      `${base}/models/:modelId/weight-trajectory`,
      ({ params, request }) => {
        const model = models.get(params.modelId)
        if (model === undefined) return new HttpResponse(null, { status: 404 })
        const url = new URL(request.url)
        const target = analysisTargetOf(
          model,
          params.modelId,
          url.searchParams.get('node_id'),
          url.searchParams.get('center_epoch'),
        )
        if ('error' in target) return HttpResponse.json(target.error, { status: 409 })
        const points = mockTrajectoryPoints(target.epochs, target.centerEpoch, target.nodeId)
        const response: Schemas['WeightTrajectoryResponse'] = {
          model_id: params.modelId,
          node_id: target.nodeId,
          center_epoch: target.centerEpoch,
          parameter_count: target.parameterCount,
          points,
          explained_variance_ratio: target.epochs.length >= 4 ? [0.82, 0.12, 0.04] : [0.9, 0.1],
        }
        return HttpResponse.json(response)
      },
    ),

    http.post<{ modelId: string }>(
      `${base}/models/:modelId/loss-landscape`,
      async ({ params, request }) => {
        const model = models.get(params.modelId)
        if (model === undefined) return new HttpResponse(null, { status: 404 })
        const body = (await request.json()) as Schemas['LossLandscapeRequest']
        const gridSize = body.grid_size ?? 15
        const rangeScale = body.range_scale ?? 1.25
        if (gridSize < 3 || gridSize > 41 || gridSize % 2 === 0) {
          return HttpResponse.json(
            { error: 'invalid_request', message: 'grid_size must be an odd number from 3 to 41' },
            { status: 400 },
          )
        }
        const target = analysisTargetOf(
          model,
          params.modelId,
          body.node_id ?? null,
          body.center_epoch === null || body.center_epoch === undefined
            ? null
            : String(body.center_epoch),
        )
        if ('error' in target) return HttpResponse.json(target.error, { status: 409 })
        const random = target.epochs.length < 3
        const trajectory = mockTrajectoryPoints(target.epochs, target.centerEpoch, target.nodeId)
        const planar = trajectory.map((p) => ({ ...p, z: 0 }))
        const response: Schemas['LossLandscapeResponse'] = {
          model_id: params.modelId,
          node_id: target.nodeId,
          center_epoch: target.centerEpoch,
          parameter_count: target.parameterCount,
          direction_kind: random ? 'random' : 'pca',
          ...mockLandscape(
            random ? [{ epoch: 0, x: 0.5, y: 0.5, z: 0 }] : planar,
            target.nodeId,
            gridSize,
            rangeScale,
          ),
          trajectory: random ? [] : planar,
          explained_variance_ratio: random ? [] : [0.82, 0.12],
        }
        return HttpResponse.json(response)
      },
    ),

    http.post<{ modelId: string }>(
      `${base}/models/:modelId/resume`,
      async ({ params, request }) => {
        const model = models.get(params.modelId)
        if (model === undefined) return new HttpResponse(null, { status: 404 })
        if (options.alreadyRunning === true) return new HttpResponse(null, { status: 409 })
        const parsed = rustResumeTrainingRequestSchema.safeParse(await request.json())
        if (!parsed.success) return new HttpResponse(null, { status: 422 })
        // 本物と同じ規則: optimizer の種類は変えられない、epoch は完了済みより大きくする
        if (parsed.data.optimizer.type !== model.config.optimizer.type) {
          return new HttpResponse(null, { status: 422 })
        }
        if (parsed.data.epoch <= model.completedEpochs)
          return new HttpResponse(null, { status: 409 })

        model.config = { ...model.config, ...parsed.data }
        model.completedEpochs = parsed.data.epoch
        model.lastRun = completedRunFromNow()
        // 再開した run は一覧の先頭に来る
        models.delete(params.modelId)
        models.set(params.modelId, model)
        const response: Schemas['StartTrainingResponse'] = {
          job_id: createJob(model.config.model_name === FAILING_MODEL_NAME, model.config),
        }
        return HttpResponse.json(response)
      },
    ),

    http.get<{ jobId: string }>(`${base}/trainings/:jobId/progress`, ({ params }) => {
      const job = jobs.get(params.jobId)
      if (job === undefined) return new HttpResponse(null, { status: 404 })
      return new HttpResponse(progressStream(job, epochs, intervalMs), {
        headers: { 'Content-Type': 'text/event-stream' },
      })
    }),

    http.post<{ jobId: string }>(`${base}/trainings/:jobId/stop`, ({ params }) => {
      const job = jobs.get(params.jobId)
      if (job === undefined) return new HttpResponse(null, { status: 404 })
      job.stopRequested = true
      // 停止はエポックの区切りで行われるので、この時点ではまだ running である
      const response: Schemas['TrainingStatusResponse'] = { status: 'running' }
      return HttpResponse.json(response)
    }),
  ]
}
