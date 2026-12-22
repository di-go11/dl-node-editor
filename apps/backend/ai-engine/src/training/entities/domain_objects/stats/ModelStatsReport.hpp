#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// 1 エポック分の、層(ノード)ごとの学習の状態。
// docs/issues/2026-12-16/層ごとの勾配ノルムと重みのノルムの記録.md の (A)〜(C)。
// 値が計算できない・意味を持たないものは std::nullopt(0 とは区別する)。
// 重みや勾配が NaN / Inf になったときは、統計量にも NaN / Inf がそのまま入る(受け取る側で扱う)。

// (A) ノード 1 つの値。パラメータを持つノードだけ。ノードのパラメータはまとめて 1 つのベクトル θ_n とみなす。
struct LayerEpochStats
{
    std::string nodeId;
    std::optional<double> gradNormMean;         // バッチごとの ‖∇θ_n‖₂ の平均(NaN / Inf のバッチを除く)。勾配がなければ nullopt
    std::optional<double> gradNormMax;          // 同じ値の最大
    double weightNorm = 0.0;                    // エポックの終わりの ‖θ_n‖₂
    std::optional<double> updateRatio;          // 最後のバッチの ‖Δθ_n‖₂ / ‖θ_n(更新前)‖₂
    std::uint32_t nonfiniteBatches = 0;         // 勾配に NaN / Inf があったバッチの数
    std::optional<double> distanceFromInit;     // ‖θ_n − θ_n(0)‖₂ / ‖θ_n(0)‖₂。初期の重みが分からなければ nullopt
    std::optional<double> cosineToInit;         // θ_n と θ_n(0) のコサイン類似度
    std::optional<double> distanceFromPrevious; // ‖θ_n − θ_n(前のエポック)‖₂ / ‖θ_n(前のエポック)‖₂
};

// (B) パラメータ・buffer 1 つの要約
struct ParameterEpochStats
{
    std::string nodeId;
    std::string name;      // weight / bias / running_mean / running_var など
    bool isBuffer = false; // BatchNorm の running_mean / running_var なら true
    std::vector<std::int64_t> shape;
    std::uint64_t numel = 0;
    double l2Norm = 0.0;
    double mean = 0.0;
    double std = 0.0; // 母標準偏差(N で割る)
    double min = 0.0;
    double max = 0.0;
    double nearZeroRatio = 0.0;            // |x| < 1e-3 の要素の割合
    std::vector<std::uint64_t> histogram;  // [min, max] を等分した区間ごとの個数。min / max が NaN / Inf なら空
};

// (C) のベクトルの作り方
enum class ChannelReduction
{
    Values,  // 1 次元のパラメータ・buffer の値そのもの(bias、BN の γ・β・running_mean・running_var)
    OutNorm, // 2 次元以上のパラメータの、0 番目の次元(出力チャネル)ごとの L2 ノルム(Conv / Linear の weight)
};

// (C) パラメータ・buffer 1 つのチャネルごとのベクトル
struct ChannelVector
{
    std::string nodeId;
    std::string name;
    bool isBuffer = false;
    ChannelReduction reduction = ChannelReduction::Values;
    std::vector<float> values;
};

struct ModelStatsReport
{
    std::vector<LayerEpochStats> layers;         // 層の並び順(graph.nodes の順)
    std::vector<ParameterEpochStats> parameters;
    std::vector<ChannelVector> channels;
    std::optional<double> gradNormMean; // モデル全体の ‖∇θ‖₂ のバッチ平均(NaN / Inf のバッチを除く)
    std::optional<double> gradNormMax;
};

// (B) のヒストグラムの区間の数
inline constexpr int kParameterHistogramBins = 32;
// (C) で記録するベクトルの長さの上限。超えるものは記録しない
inline constexpr std::size_t kMaxChannelVectorLength = 16384;
