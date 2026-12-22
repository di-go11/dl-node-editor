#pragma once

#include "training/entities/domain_objects/snapshot/SnapshotConfig.hpp"

#include <optional>

// このエポックでスナップショットを保存するか、その理由。
struct SnapshotReasons
{
    bool isInit = false;
    bool isFixed = false;
    bool isBest = false;

    bool any() const { return isInit || isFixed || isBest; }
};

// スナップショットを保存するエポックを決める(libtorch に依存しない)。
// エポックは「終了したエポック数」(1 始まり)。学習開始前の初期の重みは 0。
//   Fixed:        0、2 の累乗(1, 2, 4, 8, …)、最終エポック(totalEpochs)
//   FixedAndBest: Fixed に加えて、best が更新されたエポック。ただし前の best のスナップショットから
//                 bestMinInterval エポック以上空いたときだけ(0 なら毎回)
//   None:         保存しない
// Fixed と FixedAndBest では、学習でいちばん良かったエポック(最後の best)も必ず残す。
// その判断(保存しなかった best の重みを持っておき、学習の終わりに書く)は TrainModelUsecase が行う。
class SnapshotSchedule
{
public:
    SnapshotSchedule(const SnapshotConfig &config, unsigned int totalEpochs);

    // 学習開始前(新規の学習のときだけ呼ぶ)
    SnapshotReasons atStart() const;

    // epoch 番目のエポックが終わったとき。bestUpdated はこのエポックで best が更新されたか
    SnapshotReasons afterEpoch(unsigned int epoch, bool bestUpdated) const;

    // best を更新したエポックのスナップショットを保存できたら呼ぶ(次の間引きの基準になる)
    void markBestSaved(unsigned int epoch);

    static bool isPowerOfTwo(unsigned int value);

private:
    SnapshotConfig _config;
    unsigned int _totalEpochs;
    std::optional<unsigned int> _lastBestSaved;
};
