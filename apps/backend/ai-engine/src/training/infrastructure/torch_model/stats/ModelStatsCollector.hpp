#pragma once

#include "training/adapters/interfaces/IModelStatsCollector.hpp"
#include "training/entities/domain_objects/stats/NodeTensorLayout.hpp"

#include <ATen/Tensor.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

class IModel;

// IModelStatsCollector の libtorch による実装。
// - 勾配: 毎バッチ GPU 上でノードごとの ‖∇θ_n‖₂ を求めて足し込み、エポックの終わりに 1 回だけ CPU に読み出す
// - 重み: エポックの終わりに重みを 1 回 CPU に写し、距離・統計量・チャネルごとのベクトルを CPU で計算する
// - θ(0)(初期の重み)と θ(前のエポック)の複製は CPU に置く(GPU のメモリを使わない)
class ModelStatsCollector : public IModelStatsCollector
{
public:
    // initialParameters: 学習開始前の重み(model.parameters() と同じ並び)。distance_from_init / cosine_to_init の基準。
    //   新規の学習なら captureParameters(model) を渡す。再開で初期の重みが分からなければ nullopt(それらの値は null になる)。
    // θ(前のエポック) は、構築した時点のモデルの重み(再開なら再開に使った checkpoint の重み)から始める。
    ModelStatsCollector(std::shared_ptr<IModel> model, std::optional<std::vector<at::Tensor>> initialParameters);

    // model.parameters() の CPU・fp32 の複製を作る(モデルと記憶域を共有しない)
    static std::vector<at::Tensor> captureParameters(const IModel &model);

    void beginEpoch() override;
    void beforeLastBatch() override;
    void afterBatch() override;
    ModelStatsReport endEpoch() override;

private:
    std::shared_ptr<IModel> _model;
    std::vector<NodeTensorLayout> _layout;       // パラメータか buffer を持つノード
    std::vector<std::int64_t> _paramNode;        // パラメータ i が属するノード(_layout の添字)。パラメータを持つノードだけ
    std::vector<std::size_t> _paramNodes;        // パラメータを持つノード(_layout の添字)。(A) を出す順
    std::size_t _nodeCount = 0;                  // _layout の要素数

    std::optional<std::vector<at::Tensor>> _initial; // θ(0)(CPU・fp32)
    std::vector<at::Tensor> _previous;               // θ(前のエポック)(CPU・fp32)

    // ---- エポック内の勾配の集計(GPU 上) ----
    at::Tensor _gradSum;         // [nodeCount] float64。NaN / Inf のバッチを除いた ‖∇θ_n‖₂ の和
    at::Tensor _gradMax;         // [nodeCount] float64
    at::Tensor _finiteBatches;   // [nodeCount] int64。勾配が有限だったバッチの数
    at::Tensor _nonfiniteCount;  // [nodeCount] int64。勾配に NaN / Inf があったバッチの数
    at::Tensor _globalSum;       // [] float64。モデル全体の ‖∇θ‖₂
    at::Tensor _globalMax;
    at::Tensor _globalFinite;    // [] int64
    std::vector<std::uint64_t> _gradBatches; // ノードごとの「勾配があったバッチの数」(CPU。勾配があるかは CPU で分かる)

    // 勾配のあるパラメータの組ごとに作り直す添字(組が変わらなければ使い回す)
    std::vector<bool> _cachedGradMask;
    at::Tensor _gradIndex;    // 勾配のあるパラメータ → ノード
    at::Tensor _gradNodeMask; // [nodeCount] bool。このバッチで勾配があったノード
    at::Tensor _allIndex;     // すべてのパラメータ → ノード

    // ---- 最後のバッチの更新比 ----
    std::vector<at::Tensor> _beforeUpdate;     // 更新前の重みの複製(beforeLastBatch で作り、afterBatch で捨てる)
    at::Tensor _updateRatio;                   // [nodeCount] float64。未計算なら undefined
    std::vector<bool> _lastBatchHadGrad;       // ノードごとに、最後のバッチで勾配があったか

    void resetEpoch();
    void ensureIndexTensors(const std::vector<bool> &gradMask, const at::Device &device);
};
