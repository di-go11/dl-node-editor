#pragma once

#include "training/entities/domain_objects/LossConfig.hpp"

#include <string>
#include <vector>

// 損失のクラスごとの値(CrossEntropy の重み、Dice / Combo の除外、Focal のクラスごとの α)の規則。
// docs/issues/2026-12-23/損失のクラスごとの重みと除外.md
//
// 2 段に分けているのは、クラス数が分かる時点が違うため:
//   - 値の範囲は、依頼を受け取った時点(proto からの変換)で確かめられる
//   - 数と添字は、データセットの色表を読んでクラス数が決まったあと(学習の開始時)にしか確かめられない
// どちらも問題を日本語の説明で返す。空なら問題なし。

// 値の範囲。重みと α は 0 以上の有限の値(α は 1 以下)で、少なくとも 1 つは 0 より大きい。除外の ID は重複なし
std::vector<std::string> lossClassValueErrors(const LossConfig &config);

// クラス数との照合。重みと α はクラス数と同じ数、除外の ID は 0 〜 numClasses - 1 で、全部は外せない
std::vector<std::string> lossClassCountErrors(const LossConfig &config, int numClasses);
