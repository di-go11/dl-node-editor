#include "./TrainModelUsecase.hpp"

#include "../../entities/domain_objects/TrainParam.hpp"
#include "../../entities/domain_objects/EpochReport.hpp"
#include "../../entities/domain_objects/metrics/EpochMetrics.hpp"
#include "../../entities/domain_objects/metrics/MonitoredMetric.hpp"
#include "training/application/impl/TrainingDatasets.hpp"
#include "training/application/impl/BestMetricTracker.hpp"
#include "training/application/impl/TrainingStopToken.hpp"
#include "training/application/impl/SnapshotSchedule.hpp"
#include "training/application/interfaces/ISnapshotStore.hpp"
#include "../interfaces/IModelTrainer.hpp"
#include "training/application/interfaces/IModelEvaluator.hpp"
#include "training/application/interfaces/ICheckpointStore.hpp"
#include "training/application/interfaces/ITrainingProgressObserver.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <exception>
#include <iostream>
#include <optional>
#include <vector>

namespace
{
    uint64_t elapsedMs(std::chrono::steady_clock::time_point since)
    {
        return static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - since).count());
    }

    // スナップショットを書き(write)、書けたら記録を pending に足す。失敗しても学習は続ける(checkpoint の保存の失敗と同じ扱い)。
    // 書けたら true
    bool recordSnapshot(const std::function<std::optional<uint64_t>()> &write, unsigned int epoch,
                        const SnapshotReasons &reasons, SnapshotPrecision precision, std::vector<SnapshotRecord> &pending)
    {
        try
        {
            const std::optional<uint64_t> bytes = write();
            if (!bytes.has_value())
            {
                return false; // ディスクの空きが足りない(警告は store が出す)
            }
            SnapshotRecord record;
            record.epoch = epoch;
            record.isInit = reasons.isInit;
            record.isFixed = reasons.isFixed;
            record.isBest = reasons.isBest;
            record.precision = precision;
            record.bytes = *bytes;
            pending.push_back(record);
            std::cout << "  -> snapshot saved (epoch " << epoch << ", " << *bytes / (1024 * 1024) << " MiB)" << std::endl;
            return true;
        }
        catch (const std::exception &e)
        {
            std::cerr << "  -> snapshot save failed (epoch " << epoch << "): " << e.what() << std::endl;
            return false;
        }
    }

    bool saveSnapshot(ISnapshotStore &store, unsigned int epoch, const SnapshotReasons &reasons,
                      SnapshotPrecision precision, std::vector<SnapshotRecord> &pending)
    {
        return recordSnapshot([&] { return store.save(epoch, precision); }, epoch, reasons, precision, pending);
    }
}

TrainModelUsecase::TrainModelUsecase(const std::shared_ptr<TrainParam> &param,
                                     unsigned int saveLastEvery,
                                     const std::shared_ptr<IModelTrainer> &trainer,
                                     const std::shared_ptr<IModelEvaluator> &evaluator,
                                     const std::shared_ptr<ICheckpointStore> &checkpointStore,
                                     const std::shared_ptr<ITrainingProgressObserver> &progressObserver,
                                     const std::shared_ptr<ISnapshotStore> &snapshotStore,
                                     const SnapshotConfig &snapshotConfig)
    : _param(param),
      _saveLastEvery(saveLastEvery),
      _trainer(trainer),
      _evaluator(evaluator),
      _checkpointStore(checkpointStore),
      _progressObserver(progressObserver),
      _snapshotStore(snapshotStore),
      _snapshotConfig(snapshotConfig) {}

TrainingStatus TrainModelUsecase::execute(const TrainingDatasets &datasets,
                                          const TrainingResumeState &resume,
                                          const TrainingStopToken *stopToken)
{
    const unsigned int totalEpochs = _param->getEpochSize();
    const auto isStopRequested = [stopToken]
    { return stopToken != nullptr && stopToken->isStopRequested(); };

    if (resume.startEpoch >= totalEpochs)
    {
        // 保存済みの進捗が設定された総エポック数に既に達している。
        // 黙って 0 エポック回すと「学習した」と誤解されるため明示的に知らせる。
        std::cout << "resume: startEpoch=" << resume.startEpoch
                  << " が総エポック数 " << totalEpochs
                  << " 以上のため、実行するエポックがありません。" << std::endl;
        return TrainingStatus::Completed;
    }

    // 開始前に停止が要求されていれば、1エポックも回さずに抜ける。
    if (isStopRequested())
    {
        return TrainingStatus::Stopped;
    }

    // validation の監視指標(タスクごとに monitoredMetric() が決める。例: Segmentation は mIoU)を監視し、
    // 更新されたエポックだけ重みを保存する。
    // 再開時は過去のベストを引き継ぐ。引き継がないと最初のエポックが必ず
    // 「初回 = 改善」と判定され、より悪いモデルで best を上書きしてしまう。
    // 指標の向き(Max / Min)は評価結果のタスク種別で決まるため、最初の評価後に構築する。
    std::optional<BestMetricTracker> bestTracker;

    if (resume.startEpoch > 0)
    {
        std::cout << "resume: epoch " << resume.startEpoch << " から再開";
        if (resume.hasInitialBest)
        {
            std::cout << " (best=" << resume.initialBest << " を引き継ぎ)";
        }
        std::cout << std::endl;
    }

    // 重みのスナップショット。新規の学習なら、学習を始める前に初期の重み(エポック 0)を保存する。
    // 初期の重みは、層ごとの統計の distance_from_init を再開のときに計算し直す基準なので、精度の指定によらず fp32 で書く。
    // 保存した記録は、最初のエポックの報告に載せて送る。
    std::optional<SnapshotSchedule> snapshotSchedule;
    std::vector<SnapshotRecord> pendingSnapshots;
    // best を更新したのに保存しなかったエポック(重みは store が持っている)。学習の終わりに書く
    std::optional<unsigned int> heldBestEpoch;
    if (_snapshotStore && _snapshotConfig.policy != SnapshotPolicy::None)
    {
        snapshotSchedule.emplace(_snapshotConfig, totalEpochs);
        if (resume.startEpoch == 0)
        {
            saveSnapshot(*_snapshotStore, 0u, snapshotSchedule->atStart(), SnapshotPrecision::FP32, pendingSnapshots);
        }
    }

    // 累計時間は今回の学習の開始から数える(checkpoint は経過時間を保存していないため、再開前の分は含まない)。
    const auto trainingStart = std::chrono::steady_clock::now();

    for (unsigned int epoch = resume.startEpoch; epoch < totalEpochs; ++epoch)
    {
        const auto epochStart = std::chrono::steady_clock::now();

        const EpochMetrics trainMetrics = _trainer->trainOneEpoch(*datasets.trainDataset, epoch);
        const EpochMetrics valMetrics = _evaluator->evaluate(*datasets.validationDataset);
        const MonitoredMetric monitored = monitoredMetric(valMetrics.taskMetrics);

        if (!bestTracker.has_value())
        {
            bestTracker = resume.hasInitialBest
                              ? BestMetricTracker(monitored.mode, resume.initialBest)
                              : BestMetricTracker(monitored.mode);
        }

        // best の判定とその保存は、報告の前に行う(スナップショットの理由に best の更新を使い、記録を報告に載せるため)
        const bool bestUpdated = bestTracker->update(monitored.value);
        if (bestUpdated)
        {
            try
            {
                _checkpointStore->saveBest({epoch, bestTracker->best()});
                std::cout << "  -> best updated (val_" << monitored.name << "=" << bestTracker->best() << ")" << std::endl;
            }
            catch (const std::exception &e)
            {
                // 保存に失敗しても学習は継続する。
                std::cerr << "  -> checkpoint save failed: " << e.what() << std::endl;
            }
        }

        // 停止要求はエポックの区切りで確認する(エポックの途中では止めない)。
        // 学習の最後の best のスナップショットを、このエポックの報告に載せるため、報告の前に 1 回だけ確かめる
        const bool stopRequested = isStopRequested();
        const bool isLastEpoch = (epoch + 1u == totalEpochs);

        // スナップショットのエポックは「終了したエポック数」(DB のエポックと同じ数え方)
        const unsigned int completedEpochs = epoch + 1u;
        if (snapshotSchedule.has_value())
        {
            SnapshotReasons reasons = snapshotSchedule->afterEpoch(completedEpochs, bestUpdated);
            // best を更新したエポックを固定のエポックとして保存するときも、best の印を付ける(そのエポックの重みが残るので)
            reasons.isBest = reasons.isBest || (reasons.any() && bestUpdated);
            const bool saved = reasons.any() &&
                               saveSnapshot(*_snapshotStore, completedEpochs, reasons, _snapshotConfig.precision, pendingSnapshots);
            if (saved && reasons.isBest)
            {
                snapshotSchedule->markBestSaved(completedEpochs);
            }

            // 学習でいちばん良かったエポック(最後の best)は必ず残す。保存しなかった best の重みは持っておき、
            // そのあとの best を保存したら捨て、学習の終わり(最終エポック・停止)まで残っていたら書く
            if (bestUpdated)
            {
                try
                {
                    if (saved)
                    {
                        _snapshotStore->releaseHeld();
                        heldBestEpoch.reset();
                    }
                    else
                    {
                        _snapshotStore->hold(completedEpochs);
                        heldBestEpoch = completedEpochs;
                    }
                }
                catch (const std::exception &e)
                {
                    std::cerr << "  -> best weights hold failed (epoch " << completedEpochs << "): " << e.what() << std::endl;
                    heldBestEpoch.reset();
                }
            }
            if (heldBestEpoch.has_value() && (isLastEpoch || stopRequested))
            {
                SnapshotReasons heldReasons;
                heldReasons.isBest = true;
                const SnapshotPrecision precision = _snapshotConfig.precision;
                if (recordSnapshot([&] { return _snapshotStore->saveHeld(precision); }, *heldBestEpoch, heldReasons,
                                   precision, pendingSnapshots))
                {
                    std::cout << "  -> (best のエポック " << *heldBestEpoch << " の重みを、学習の終わりに保存しました)" << std::endl;
                }
                _snapshotStore->releaseHeld();
                heldBestEpoch.reset();
                std::sort(pendingSnapshots.begin(), pendingSnapshots.end(),
                          [](const SnapshotRecord &a, const SnapshotRecord &b) { return a.epoch < b.epoch; });
            }
        }

        EpochReport report;
        report.epoch = epoch;
        report.trainLoss = trainMetrics.loss;
        report.validation = valMetrics;
        report.epochElapsedMs = elapsedMs(epochStart);
        report.totalElapsedMs = elapsedMs(trainingStart);
        // 式から計算し直さず、Optimizer が実際に使った値を送る(フロントで式を二重に持たないため)
        report.learningRate = _trainer->learningRate();
        report.modelStats = _trainer->modelStats();
        report.snapshots = std::move(pendingSnapshots);
        pendingSnapshots.clear();
        _progressObserver->onEpochCompleted(report);

        // 中断・再開用の「直近」チェックポイント。best と違い指標に関係なく書く。
        // meta.epoch は「最後に完了したエポック」なので、再開側は epoch + 1 から始める。
        // 最終エポックと、停止要求で抜けるエポックは、頻度設定にかかわらず必ず保存する(末尾の進捗を捨てないため)。
        const unsigned int interval = _saveLastEvery == 0u ? 1u : _saveLastEvery;
        if (((epoch + 1u) % interval == 0u) || isLastEpoch || stopRequested)
        {
            try
            {
                _checkpointStore->saveLast({epoch, bestTracker->best()});
            }
            catch (const std::exception &e)
            {
                std::cerr << "  -> last checkpoint save failed: " << e.what() << std::endl;
            }
        }

        // 最終エポックで停止要求が来た場合は、学習自体は最後まで終わっているので Completed とする。
        if (stopRequested && !isLastEpoch)
        {
            return TrainingStatus::Stopped;
        }
    }

    return TrainingStatus::Completed;
}
