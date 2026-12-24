#pragma once

// 重みのスナップショットをいつ・どの精度で保存するか(学習の設定)。
// docs/issues/2026-12-16/層ごとの勾配ノルムと重みのノルムの記録.md の (D)。

enum class SnapshotPolicy
{
    None,         // 保存しない
    Fixed,        // 0(初期の重み)、2 の累乗のエポック、最終エポック、学習でいちばん良かったエポック(既定)
    FixedAndBest, // Fixed に加えて、best が更新されたエポック(bestMinInterval で間引く)
};

enum class SnapshotPrecision
{
    FP32, // 既定。記録した指標がそのまま再現できる
    FP16, // 大きさが半分。近いエポックどうしの差を計算するには向かない
};

struct SnapshotConfig
{
    SnapshotPolicy policy = SnapshotPolicy::Fixed;
    SnapshotPrecision precision = SnapshotPrecision::FP32;
    // FixedAndBest のとき、前の best のスナップショットから何エポック以上空いたら次を保存するか。0 なら間引かない
    unsigned int bestMinInterval = 5;
};
