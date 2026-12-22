// 層ごとの学習の状態(ModelStatsCollector)のテスト。
// docs/issues/2026-12-16/層ごとの勾配ノルムと重みのノルムの記録.md の (A)〜(C)。
//
// Conv2D(1x1) → BatchNorm → Conv2D(1x1) の小さいモデルで、集計器の値が、
// 同じテンソルから独立に計算した値と一致することを確かめる。

#include <cmath>
#include <iostream>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "training/entities/domain_objects/model_graph/dag/GraphValidation.hpp"
#include "training/entities/domain_objects/model_graph/dag/ModelGraphBuilder.hpp"
#include "training/entities/domain_objects/model_graph/layers/BatchNormSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/Conv2DSpec.hpp"
#include "training/entities/domain_objects/model_graph/NodeSpec.hpp"
#include "training/infrastructure/torch_func/CrossEntropy.hpp"
#include "training/infrastructure/torch_func/SGDOptimizer.hpp"
#include "training/infrastructure/torch_func/TorchLayerBuilder.hpp"
#include "training/infrastructure/torch_model/TorchModel.hpp"
#include "training/infrastructure/torch_model/stats/ModelStatsCollector.hpp"

namespace
{
const ComputeDevice kCpu{ComputeDeviceType::Cpu, 0};

int failureCount = 0;

void check(bool condition, const std::string &message)
{
    std::cout << (condition ? "[PASS] " : "[FAIL] ") << message << std::endl;
    if (!condition)
    {
        ++failureCount;
    }
}

bool near(double a, double b, double tol = 1e-5)
{
    return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b));
}

bool nearOpt(const std::optional<double> &a, double b, double tol = 1e-5)
{
    return a.has_value() && near(*a, b, tol);
}

ModelGraph makeGraph()
{
    ModelGraphBuilder graph;
    Conv2DSpec conv1;
    conv1.inChannels = 3;
    conv1.outChannels = 4;
    conv1.kernelSize = 1;
    graph.add(NodeSpec{conv1});
    BatchNormSpec bn;
    bn.numFeatures = 4;
    graph.add(NodeSpec{bn});
    Conv2DSpec conv2;
    conv2.inChannels = 4;
    conv2.outChannels = 2;
    conv2.kernelSize = 1;
    graph.add(NodeSpec{conv2});
    return graph.build();
}

struct Fixture
{
    std::shared_ptr<TorchModel> model;
    std::vector<at::Tensor> params;
    std::shared_ptr<SGDOptimizer> optimizer;
    CrossEntropy loss;
    at::Tensor input = torch::randn({2, 3, 4, 4});
    at::Tensor target = torch::randint(0, 2, {2, 4, 4}, torch::TensorOptions().dtype(torch::kInt64));

    explicit Fixture(const ComputeDevice &device = kCpu)
    {
        TorchLayerBuilder builder;
        model = std::make_shared<TorchModel>(ValidatedModelGraph::create(makeGraph()), builder, device, FloatPrecision::FP32);
        params = model->parameters();
        optimizer = std::make_shared<SGDOptimizer>(params, 0.1);
        model->setTrain();
    }

    void step() { model->trainStep(input, target, loss, *optimizer); }
};

// ノード n のパラメータ(layout の範囲)の L2 ノルム
double nodeNorm(const std::vector<at::Tensor> &tensors, const NodeTensorLayout &node)
{
    double sq = 0.0;
    for (std::size_t k = 0; k < node.parameterNames.size(); ++k)
    {
        sq += tensors[node.parameterOffset + k].detach().to(torch::kFloat64).pow(2).sum().item<double>();
    }
    return std::sqrt(sq);
}

std::vector<at::Tensor> clones(const std::vector<at::Tensor> &tensors)
{
    std::vector<at::Tensor> out;
    for (const at::Tensor &t : tensors)
    {
        out.push_back(t.detach().clone());
    }
    return out;
}

std::vector<at::Tensor> grads(const std::vector<at::Tensor> &params)
{
    std::vector<at::Tensor> out;
    for (const at::Tensor &p : params)
    {
        out.push_back(p.grad().detach().clone());
    }
    return out;
}

std::vector<at::Tensor> diff(const std::vector<at::Tensor> &a, const std::vector<at::Tensor> &b)
{
    std::vector<at::Tensor> out;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        out.push_back(a[i].detach() - b[i].detach());
    }
    return out;
}
// 集計器の値が、同じテンソルから独立に計算した値と一致することを、指定の device で確かめる。
// GPU では集計を GPU 上で行い(_foreach_norm など)、最後に CPU に写すので、CPU と別に確かめる
void checkAgainstIndependentValues(const ComputeDevice &device, const std::string &prefix)
{
    const auto chk = [&](bool condition, const std::string &message) { check(condition, prefix + message); };
        Fixture f(device);
        const std::vector<NodeTensorLayout> layout = f.model->nodeTensorLayout();
        chk(layout.size() == 3u, "layout: Conv・BN・Conv の 3 ノード");

        const std::vector<at::Tensor> initial = clones(f.params);
        ModelStatsCollector collector(f.model, ModelStatsCollector::captureParameters(*f.model));

        // 3 バッチ。ノードごとの ‖∇θ_n‖₂ を自分で記録する
        std::vector<std::vector<double>> perBatch(layout.size());
        std::vector<at::Tensor> beforeLast;
        collector.beginEpoch();
        for (int b = 0; b < 3; ++b)
        {
            if (b == 2)
            {
                collector.beforeLastBatch();
                beforeLast = clones(f.params);
            }
            f.step();
            collector.afterBatch();
            const std::vector<at::Tensor> g = grads(f.params);
            for (std::size_t n = 0; n < layout.size(); ++n)
            {
                perBatch[n].push_back(nodeNorm(g, layout[n]));
            }
        }
        const ModelStatsReport report = collector.endEpoch();

        chk(report.layers.size() == 3u, "(A) パラメータを持つ 3 ノードが記録される");
        for (std::size_t n = 0; n < layout.size() && n < report.layers.size(); ++n)
        {
            const LayerEpochStats &layer = report.layers[n];
            const std::string label = "(A) ノード " + layer.nodeId + ": ";
            chk(layer.nodeId == layout[n].nodeId, label + "ノードの並びが layout と同じ");

            double sum = 0.0, max = 0.0;
            for (double v : perBatch[n])
            {
                sum += v;
                max = std::max(max, v);
            }
            chk(nearOpt(layer.gradNormMean, sum / 3.0), label + "grad_norm_mean がバッチごとの ‖∇θ_n‖₂ の平均");
            chk(nearOpt(layer.gradNormMax, max), label + "grad_norm_max がバッチごとの ‖∇θ_n‖₂ の最大");
            chk(near(layer.weightNorm, nodeNorm(f.params, layout[n])), label + "weight_norm が ‖θ_n‖₂");
            chk(nearOpt(layer.updateRatio, nodeNorm(diff(f.params, beforeLast), layout[n]) / nodeNorm(beforeLast, layout[n])),
                  label + "update_ratio が最後のバッチの ‖Δθ_n‖ / ‖θ_n(更新前)‖");
            const double dInit = nodeNorm(diff(f.params, initial), layout[n]) / nodeNorm(initial, layout[n]);
            chk(nearOpt(layer.distanceFromInit, dInit), label + "distance_from_init が ‖θ_n − θ_n(0)‖ / ‖θ_n(0)‖");
            chk(nearOpt(layer.distanceFromPrevious, dInit), label + "最初のエポックは distance_from_previous = distance_from_init");
            chk(layer.cosineToInit.has_value() && *layer.cosineToInit <= 1.0 + 1e-9 && *layer.cosineToInit > 0.5,
                  label + "cosine_to_init は 1 以下で、少し動いただけなので 1 に近い");
            chk(layer.nonfiniteBatches == 0u, label + "nonfinite_batches は 0");
        }
        chk(report.gradNormMean.has_value() && report.gradNormMax.has_value(), "(A) モデル全体の勾配ノルムがある");

        // (B) パラメータごとの要約
        const at::Tensor convWeight = f.params[layout[0].parameterOffset].detach();
        const ParameterEpochStats *convStats = nullptr;
        const ParameterEpochStats *runningVar = nullptr;
        bool hasTracked = false;
        for (const ParameterEpochStats &p : report.parameters)
        {
            if (p.nodeId == layout[0].nodeId && p.name == "weight")
            {
                convStats = &p;
            }
            if (p.nodeId == layout[1].nodeId && p.name == "running_var")
            {
                runningVar = &p;
            }
            hasTracked = hasTracked || p.name == "num_batches_tracked";
        }
        chk(convStats != nullptr, "(B) Conv の weight の要約がある");
        if (convStats != nullptr)
        {
            chk(convStats->shape == std::vector<std::int64_t>{4, 3, 1, 1} && convStats->numel == 12u, "(B) 形と要素数");
            chk(near(convStats->l2Norm, convWeight.norm().item<double>()), "(B) l2_norm");
            chk(near(convStats->mean, convWeight.mean().item<double>()), "(B) mean");
            chk(near(convStats->min, convWeight.min().item<double>()) && near(convStats->max, convWeight.max().item<double>()),
                  "(B) min / max");
            std::uint64_t total = 0;
            for (std::uint64_t c : convStats->histogram)
            {
                total += c;
            }
            chk(convStats->histogram.size() == static_cast<std::size_t>(kParameterHistogramBins) && total == 12u,
                  "(B) ヒストグラムは 32 区間で、合計が要素数");
            chk(!convStats->isBuffer, "(B) パラメータは is_buffer = false");
        }
        chk(runningVar != nullptr && runningVar->isBuffer, "(B) BN の running_var は buffer として記録される");
        chk(!hasTracked, "(B) num_batches_tracked(整数)は記録しない");

        // (C) チャネルごとのベクトル
        const ChannelVector *convOut = nullptr;
        const ChannelVector *gamma = nullptr;
        for (const ChannelVector &c : report.channels)
        {
            if (c.nodeId == layout[0].nodeId && c.name == "weight")
            {
                convOut = &c;
            }
            if (c.nodeId == layout[1].nodeId && c.name == "weight")
            {
                gamma = &c;
            }
        }
        chk(convOut != nullptr && convOut->reduction == ChannelReduction::OutNorm && convOut->values.size() == 4u,
              "(C) Conv の weight は出力チャネルごとのノルム(長さ 4)");
        if (convOut != nullptr && convOut->values.size() == 4u)
        {
            const at::Tensor expected = convWeight.reshape({4, -1}).norm(2, 1);
            bool same = true;
            for (int i = 0; i < 4; ++i)
            {
                same = same && near(convOut->values[i], expected[i].item<double>(), 1e-4);
            }
            chk(same, "(C) 出力チャネルごとのノルムが一致する");
        }
        chk(gamma != nullptr && gamma->reduction == ChannelReduction::Values && gamma->values.size() == 4u,
              "(C) BN の γ は値そのもの(長さ 4)");

        // 2 エポック目: distance_from_previous は 1 エポック目の終わりからの距離になる
        const std::vector<at::Tensor> afterFirst = clones(f.params);
        collector.beginEpoch();
        f.step();
        collector.afterBatch();
        const ModelStatsReport second = collector.endEpoch();
        chk(second.layers.size() == 3u &&
                  nearOpt(second.layers[0].distanceFromPrevious,
                          nodeNorm(diff(f.params, afterFirst), layout[0]) / nodeNorm(afterFirst, layout[0])),
              "2 エポック目の distance_from_previous は前のエポックの終わりからの距離");
        chk(second.layers.size() == 3u && !second.layers[0].updateRatio.has_value(),
              "beforeLastBatch を呼ばなかったエポックの update_ratio は null");
    }
} // namespace

int main()
{
    torch::manual_seed(0);

    // ---------- 値が独立に計算した値と一致する(CPU、CUDA があれば GPU でも)----------
    checkAgainstIndependentValues(kCpu, "");
    if (torch::cuda::is_available())
    {
        checkAgainstIndependentValues(ComputeDevice{ComputeDeviceType::Cuda, 0}, "[cuda] ");
    }
    else
    {
        std::cout << "[SKIP] CUDA がないので、GPU での集計は確かめない" << std::endl;
    }

    // ---------- NaN の勾配・勾配のないノード ----------
    {
        Fixture f;
        const std::vector<NodeTensorLayout> layout = f.model->nodeTensorLayout();
        ModelStatsCollector collector(f.model, std::nullopt);
        collector.beginEpoch();

        f.step();
        const double firstNorm = nodeNorm(grads(f.params), layout[0]);
        collector.afterBatch();

        f.step();
        // ノード 0 の勾配に NaN を入れ、ノード 2 の勾配をなくす
        f.params[layout[0].parameterOffset].mutable_grad().fill_(std::nan(""));
        for (std::size_t k = 0; k < layout[2].parameterNames.size(); ++k)
        {
            f.params[layout[2].parameterOffset + k].mutable_grad() = at::Tensor();
        }
        collector.afterBatch();
        const ModelStatsReport report = collector.endEpoch();

        check(report.layers.size() == 3u, "NaN: 3 ノードが記録される");
        if (report.layers.size() == 3u)
        {
            check(report.layers[0].nonfiniteBatches == 1u, "NaN: NaN を入れたバッチが nonfinite_batches に数えられる");
            check(nearOpt(report.layers[0].gradNormMean, firstNorm) && nearOpt(report.layers[0].gradNormMax, firstNorm),
                  "NaN: NaN のバッチは平均と最大から除かれる");
            check(report.layers[2].gradNormMean.has_value(), "勾配が 1 バッチでもあれば grad_norm_mean は値を持つ");
            check(!report.layers[0].distanceFromInit.has_value() && !report.layers[0].cosineToInit.has_value(),
                  "初期の重みを渡さなければ distance_from_init / cosine_to_init は null");
        }

        // すべてのバッチで勾配がないノードは null
        collector.beginEpoch();
        f.step();
        for (std::size_t k = 0; k < layout[2].parameterNames.size(); ++k)
        {
            f.params[layout[2].parameterOffset + k].mutable_grad() = at::Tensor();
        }
        collector.afterBatch();
        const ModelStatsReport noGrad = collector.endEpoch();
        check(noGrad.layers.size() == 3u && !noGrad.layers[2].gradNormMean.has_value() &&
                  !noGrad.layers[2].gradNormMax.has_value() && noGrad.layers[2].nonfiniteBatches == 0u,
              "勾配が一度もなかったノードの grad_norm_* は null(0 ではない)");
        check(noGrad.layers.size() == 3u && noGrad.layers[0].gradNormMean.has_value(),
              "勾配のあったノードは値を持つ");
    }

    // ---------- 集計しても学習の結果は変わらない ----------
    {
        torch::manual_seed(1);
        Fixture a;
        torch::manual_seed(1);
        Fixture b;
        ModelStatsCollector collector(b.model, ModelStatsCollector::captureParameters(*b.model));
        collector.beginEpoch();
        for (int i = 0; i < 3; ++i)
        {
            a.step();
            if (i == 2)
            {
                collector.beforeLastBatch();
            }
            b.step();
            collector.afterBatch();
        }
        collector.endEpoch();
        bool same = true;
        for (std::size_t i = 0; i < a.params.size(); ++i)
        {
            same = same && torch::equal(a.params[i], b.params[i]);
        }
        check(same, "集計を入れても重みは集計なしと同じ");
    }

    if (failureCount == 0)
    {
        std::cout << "All model stats tests passed." << std::endl;
        return 0;
    }
    std::cout << failureCount << " test(s) failed." << std::endl;
    return 1;
}
