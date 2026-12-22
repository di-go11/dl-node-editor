#pragma once

#include <cstdint>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

// 最適化軌跡と損失ランドスケープ(docs/issues/2026-12-22/最適化軌跡と損失ランドスケープ.md)。
// どちらも、学習中に保存した重みのスナップショットから計算する。

// 解析の対象。nodeId が空ならモデル全体、あればそのノードのパラメータだけ
struct WeightAnalysisTarget
{
    std::string modelId;
    std::string nodeId;
    // 中心にするスナップショットのエポック。なければ最後のスナップショット
    std::optional<unsigned int> centerEpoch;
};

// 軌跡・地形の 1 点。座標は中心のスナップショットからのずれを、主成分の方向に射影したもの
struct TrajectoryPoint
{
    unsigned int epoch = 0;
    double x = 0.0;
    double y = 0.0;
    double z = 0.0;
};

// (B) 最適化軌跡: スナップショットを主成分分析で 3 次元に落とした点の列
struct WeightTrajectory
{
    unsigned int centerEpoch = 0;
    std::uint64_t parameterCount = 0;      // 対象のパラメータの要素数
    std::vector<TrajectoryPoint> points;   // エポックの順
    std::vector<double> explainedVarianceRatio; // 主成分 1・2・3 が軌跡の広がりのうちに占める割合
};

enum class LandscapeDirectionKind
{
    Pca,    // 軌跡の主成分 1・2(軌跡が実際に通った面)
    Random, // スナップショットが足りないときの、フィルタごとに大きさをそろえた乱数の方向
};

struct LossLandscapeOptions
{
    unsigned int gridSize = 15;  // 一辺の点の数(奇数。中心が格子の点になる)
    unsigned int batchCount = 4; // 検証データの先頭から使うバッチの数
    double rangeScale = 1.25;    // 軌跡の広がりの何倍まで描くか
};

// (A) 損失ランドスケープ: 中心のまわりの 2 方向の格子での loss と、勾配をその面に射影したもの
struct LossLandscape
{
    unsigned int centerEpoch = 0;
    std::uint64_t parameterCount = 0;
    LandscapeDirectionKind directionKind = LandscapeDirectionKind::Pca;
    std::vector<double> xs;      // 方向 1 の座標(gridSize 個)
    std::vector<double> ys;      // 方向 2 の座標
    std::vector<double> losses;  // 行 = ys、列 = xs(losses[iy * gridSize + ix])
    std::vector<double> gradX;   // −∇L・d1(下り坂の向きの成分)
    std::vector<double> gradY;   // −∇L・d2
    std::vector<TrajectoryPoint> trajectory; // 面に射影した軌跡(Pca のときだけ。z は使わない)
    std::vector<double> explainedVarianceRatio; // 方向 1・2 の寄与率(Pca のときだけ)
};

// 解析を始められない(スナップショットがない・指定のエポックやノードがない・学習中 など)
class WeightAnalysisPreconditionError : public std::runtime_error
{
public:
    using std::runtime_error::runtime_error;
};
