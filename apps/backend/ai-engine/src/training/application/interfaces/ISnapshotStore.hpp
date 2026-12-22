#pragma once

#include "training/entities/domain_objects/snapshot/SnapshotConfig.hpp"

#include <cstdint>
#include <optional>

// 重みのスナップショット(全パラメータと buffer。optimizer の状態は入れない)の保存先。
// 置き場所・形式は infrastructure 実装が決める。
class ISnapshotStore
{
public:
    virtual ~ISnapshotStore() = default;

    // epoch(終了したエポック数。初期の重みは 0)のスナップショットを書く。同じエポックのものがあれば上書きする。
    // 書いたらファイルの大きさを返す。ディスクの空きが足りず書かなかったら nullopt。
    // 書き込みに失敗したら例外を投げる(呼び出し側は学習を続ける)。
    virtual std::optional<std::uint64_t> save(unsigned int epoch, SnapshotPrecision precision) = 0;

    // 今の重みを、後で書けるように複製して持っておく(前に持っていたものは捨てる)。
    // best を更新したのに保存しなかったエポック(間引き・固定のエポックでない)の重みを、学習の終わりに残すために使う。
    virtual void hold(unsigned int epoch) = 0;

    // hold した重みを、hold したときのエポックのスナップショットとして書く。戻り値と例外は save と同じ。
    // 持っていなければ nullopt
    virtual std::optional<std::uint64_t> saveHeld(SnapshotPrecision precision) = 0;

    // hold した重みを捨てる(そのあとの best を保存したとき)
    virtual void releaseHeld() = 0;
};
