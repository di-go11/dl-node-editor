#pragma once

#include "training/entities/domain_objects/snapshot/SnapshotConfig.hpp"

#include <cstdint>

// 保存したスナップショット 1 つの記録。進捗で Rust に送り、DB に残す。
// epoch は DB と同じく「終了したエポック数」(1 始まり)。学習開始前の初期の重みは 0。
struct SnapshotRecord
{
    unsigned int epoch = 0;
    bool isInit = false;  // 学習開始前の初期の重み
    bool isFixed = false; // 2 の累乗のエポック・最終エポック
    bool isBest = false;  // best が更新されたエポック
    SnapshotPrecision precision = SnapshotPrecision::FP32;
    std::uint64_t bytes = 0; // ファイルの大きさ
};
