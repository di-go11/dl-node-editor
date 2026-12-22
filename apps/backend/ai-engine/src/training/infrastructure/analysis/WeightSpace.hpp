#pragma once

#include "training/entities/domain_objects/analysis/WeightAnalysis.hpp"

#include <ATen/Tensor.h>

#include <cstdint>
#include <vector>

class IModel;
class ILoss;

namespace training::infrastructure::analysis
{
    // 主成分分析の結果。方向は対象のテンソルごとに分けて持つ(directions[i][t])。CPU・fp32、全体で長さ 1
    struct PrincipalDirections
    {
        std::vector<std::vector<at::Tensor>> directions;
        std::vector<std::vector<double>> coordinates; // [スナップショット k][方向 i]。中心は 0
        std::vector<double> explainedVarianceRatio;   // [方向 i]
    };

    // snapshots[k][t]: スナップショット k の対象のテンソル t(CPU・fp32)。
    // 中心(centerIndex)からのずれ θ_k − θ_c の主成分を maxDims 個まで求める(Li et al. 2018 と同じく中心で引く)。
    // 寄与が 0 の方向(スナップショットが少ない・すべて同じ)は返さない。
    // 全体の行列(スナップショット数 × 要素数)は作らず、テンソルごとにグラム行列を足して求める(メモリを抑えるため)。
    PrincipalDirections principalDirections(const std::vector<std::vector<at::Tensor>> &snapshots, std::size_t centerIndex,
                                            int maxDims);

    // フィルタごとに大きさをそろえた乱数の方向(Li et al. 2018 の filter normalization)。
    // 2 次元以上のテンソルは出力チャネル(0 番目の次元)ごとに、中心の重みと同じノルムにする。
    // 1 次元以下(bias・BN)は、includeVectors が false なら 0(動かさない。Li et al. と同じ)、
    // true ならテンソル全体で中心と同じノルムにする(BN だけのノードを調べるとき)。seed で決まる
    std::vector<at::Tensor> filterNormalizedDirection(const std::vector<at::Tensor> &center, std::uint64_t seed,
                                                      bool includeVectors = false);

    // 評価に使うバッチ(device に置いたもの)
    struct LandscapeBatch
    {
        at::Tensor input;
        at::Tensor target;
    };

    // model のパラメータのうち indices のものを、中心 + x・d1 + y・d2 に置き換えながら、格子の各点で
    // loss(batches の平均)と −∇L・d1、−∇L・d2 を求める。ほかのパラメータは今の値のまま。
    // モデルは eval にし(BN は保存した統計量を使う)、終わったら対象のパラメータを中心の値に戻す。
    // d1・d2 は indices と同じ並びの CPU のテンソル。xs・ys は格子の座標。
    void evaluateLandscape(IModel &model, ILoss &loss, const std::vector<LandscapeBatch> &batches,
                           const std::vector<std::size_t> &indices, const std::vector<at::Tensor> &d1,
                           const std::vector<at::Tensor> &d2, LossLandscape &landscape);
}
