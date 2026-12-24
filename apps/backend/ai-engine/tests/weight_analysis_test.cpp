// 最適化軌跡と損失ランドスケープ(docs/issues/2026-12-22/最適化軌跡と損失ランドスケープ.md)
//   - 主成分分析: 座標でずれの大きさが再現できる・方向が正規直交・寄与率の和が 1
//   - フィルタごとに大きさをそろえた乱数の方向
//   - 地形: 中心の loss がそのまま計算した値と一致・勾配の射影が差分と一致・評価の後に重みが戻る
//   - スナップショットからの軌跡(モデル全体・ノード 1 つ・始められないとき)
#include <cmath>
#include <filesystem>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "checkpoint/infrastructure/torch/SnapshotStore.hpp"
#include "training/WeightAnalysisJob.hpp"
#include "training/entities/domain_objects/model_graph/NodeSpec.hpp"
#include "training/entities/domain_objects/model_graph/dag/GraphValidation.hpp"
#include "training/entities/domain_objects/model_graph/dag/ModelGraphBuilder.hpp"
#include "training/entities/domain_objects/model_graph/layers/BatchNormSpec.hpp"
#include "training/entities/domain_objects/model_graph/layers/Conv2DSpec.hpp"
#include "training/infrastructure/analysis/WeightSpace.hpp"
#include "training/infrastructure/torch_func/CrossEntropy.hpp"
#include "training/infrastructure/torch_func/SGDOptimizer.hpp"
#include "training/infrastructure/torch_func/TorchLayerBuilder.hpp"
#include "training/infrastructure/torch_model/TorchModel.hpp"

#ifndef WEIGHT_ANALYSIS_TEST_DIR
#define WEIGHT_ANALYSIS_TEST_DIR "weight_analysis_test_tmp"
#endif

namespace analysis = training::infrastructure::analysis;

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

bool near(double a, double b, double tol)
{
    return std::fabs(a - b) <= tol * std::max(1.0, std::fabs(b));
}

double dot(const std::vector<at::Tensor> &a, const std::vector<at::Tensor> &b)
{
    double sum = 0.0;
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        sum += (a[i].to(torch::kFloat64) * b[i].to(torch::kFloat64)).sum().item<double>();
    }
    return sum;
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

std::shared_ptr<TorchModel> makeModel()
{
    TorchLayerBuilder builder;
    return std::make_shared<TorchModel>(ValidatedModelGraph::create(makeGraph()), builder, kCpu, FloatPrecision::FP32);
}

void testPrincipalDirections()
{
    torch::manual_seed(0);
    const std::vector<at::Tensor> center{torch::randn({3, 4}), torch::randn({5})};
    const std::vector<at::Tensor> u{torch::randn({3, 4}), torch::randn({5})};
    const std::vector<at::Tensor> v{torch::randn({3, 4}), torch::randn({5})};
    const std::vector<std::pair<double, double>> ab{{2.0, -1.0}, {1.0, 0.5}, {0.3, 0.2}, {0.0, 0.0}};
    std::vector<std::vector<at::Tensor>> snapshots;
    for (const auto &[a, b] : ab)
    {
        snapshots.push_back({center[0] + a * u[0] + b * v[0], center[1] + a * u[1] + b * v[1]});
    }
    const analysis::PrincipalDirections pca = analysis::principalDirections(snapshots, 3, 3);

    check(pca.directions.size() == 2, "pca: ずれが 2 次元なら、方向は 2 つだけ返る");
    double ratioSum = 0.0;
    for (const double r : pca.explainedVarianceRatio)
    {
        ratioSum += r;
    }
    check(near(ratioSum, 1.0, 1e-9), "pca: 寄与率の和が 1");
    check(pca.explainedVarianceRatio[0] >= pca.explainedVarianceRatio[1], "pca: 寄与率は大きい順");
    check(near(dot(pca.directions[0], pca.directions[0]), 1.0, 1e-5) &&
              near(dot(pca.directions[1], pca.directions[1]), 1.0, 1e-5),
          "pca: 方向の長さが 1");
    check(std::fabs(dot(pca.directions[0], pca.directions[1])) < 1e-5, "pca: 方向どうしが直交");
    check(pca.coordinates[3][0] == 0.0 && pca.coordinates[3][1] == 0.0, "pca: 中心の座標は 0");

    bool reproduced = true;
    for (std::size_t k = 0; k < snapshots.size(); ++k)
    {
        std::vector<at::Tensor> diff{snapshots[k][0] - center[0], snapshots[k][1] - center[1]};
        const double squared = dot(diff, diff);
        const double fromCoords = pca.coordinates[k][0] * pca.coordinates[k][0] + pca.coordinates[k][1] * pca.coordinates[k][1];
        // 座標 = (θ_k − θ_c)・u_i
        const double c0 = dot(diff, pca.directions[0]);
        reproduced = reproduced && near(squared, fromCoords, 1e-5) && near(c0, pca.coordinates[k][0], 1e-4);
    }
    check(reproduced, "pca: 座標の二乗和がずれの大きさの二乗と一致し、座標は方向への射影");

    const analysis::PrincipalDirections single = analysis::principalDirections({center}, 0, 3);
    check(single.directions.empty(), "pca: スナップショットが 1 つなら方向はない");
}

void testFilterNormalizedDirection()
{
    torch::manual_seed(1);
    const std::vector<at::Tensor> center{torch::randn({4, 3, 1, 1}), torch::randn({4})};
    const std::vector<at::Tensor> d = analysis::filterNormalizedDirection(center, 7);
    const at::Tensor wNorm = center[0].reshape({4, -1}).norm(2, 1);
    const at::Tensor dNorm = d[0].reshape({4, -1}).norm(2, 1);
    check(torch::allclose(wNorm, dNorm, 1e-5, 1e-6), "random: 出力チャネルごとのノルムが中心の重みと同じ");
    check(d[1].abs().sum().item<double>() == 0.0, "random: 1 次元のパラメータは動かさない(既定)");
    const std::vector<at::Tensor> withVectors = analysis::filterNormalizedDirection(center, 7, true);
    check(near(withVectors[1].norm().item<double>(), center[1].norm().item<double>(), 1e-5),
          "random: includeVectors なら 1 次元のパラメータも中心と同じノルム");
    const std::vector<at::Tensor> again = analysis::filterNormalizedDirection(center, 7);
    check(torch::equal(again[0], d[0]), "random: 同じ seed なら同じ方向");
}

double lossAt(TorchModel &model, CrossEntropy &loss, const at::Tensor &input, const at::Tensor &target)
{
    torch::NoGradGuard noGrad;
    model.setEval();
    at::Tensor out;
    loss.lossOut(model.forward(input), target, out);
    return out.item<double>();
}

void testEvaluateLandscape()
{
    torch::manual_seed(2);
    const std::shared_ptr<TorchModel> model = makeModel();
    CrossEntropy loss;
    const at::Tensor input = torch::randn({2, 3, 4, 4});
    const at::Tensor target = torch::randint(0, 2, {2, 4, 4}, torch::TensorOptions().dtype(torch::kInt64));
    const std::vector<at::Tensor> params = model->parameters();
    const std::vector<std::size_t> indices{0, 1}; // conv1 の weight と bias
    std::vector<at::Tensor> before;
    for (const at::Tensor &p : params)
    {
        before.push_back(p.detach().clone());
    }
    const std::vector<at::Tensor> d1{torch::randn(params[0].sizes()) * 0.1, torch::randn(params[1].sizes()) * 0.1};
    const std::vector<at::Tensor> d2{torch::randn(params[0].sizes()) * 0.1, torch::randn(params[1].sizes()) * 0.1};

    const double h = 1e-2;
    LossLandscape landscape;
    landscape.xs = {-h, 0.0, h};
    landscape.ys = {-h, 0.0, h};
    analysis::evaluateLandscape(*model, loss, {{input, target}}, indices, d1, d2, landscape);

    check(landscape.losses.size() == 9 && landscape.gradX.size() == 9 && landscape.gradY.size() == 9, "landscape: 格子の点の数");
    const double direct = lossAt(*model, loss, input, target);
    check(near(landscape.losses[4], direct, 1e-5), "landscape: 中心の loss がそのまま計算した値と一致");
    // −∇L・d1 ≈ −(L(h,0) − L(−h,0)) / 2h
    const double fdX = -(landscape.losses[5] - landscape.losses[3]) / (2.0 * h);
    const double fdY = -(landscape.losses[7] - landscape.losses[1]) / (2.0 * h);
    check(near(landscape.gradX[4], fdX, 2e-2), "landscape: 方向 1 への勾配の射影が差分と一致 (" +
                                                   std::to_string(landscape.gradX[4]) + " vs " + std::to_string(fdX) + ")");
    check(near(landscape.gradY[4], fdY, 2e-2), "landscape: 方向 2 への勾配の射影が差分と一致 (" +
                                                   std::to_string(landscape.gradY[4]) + " vs " + std::to_string(fdY) + ")");

    bool restored = true;
    bool gradsCleared = true;
    for (std::size_t i = 0; i < params.size(); ++i)
    {
        restored = restored && torch::equal(params[i].detach(), before[i]);
        restored = restored && params[i].requires_grad();
        gradsCleared = gradsCleared && !params[i].grad().defined();
    }
    check(restored, "landscape: 評価の後、重みと requires_grad が元に戻る");
    check(gradsCleared, "landscape: 勾配を残さない");
}

void testTrajectoryFromSnapshots()
{
    const std::string dir = WEIGHT_ANALYSIS_TEST_DIR;
    std::filesystem::remove_all(dir);
    torch::manual_seed(3);
    const std::shared_ptr<TorchModel> model = makeModel();
    checkpoint::infrastructure::libtorch::SnapshotStore store(model, dir, "m1", makeGraph(), 0);
    std::vector<at::Tensor> params = model->parameters();
    SGDOptimizer optimizer(params, 0.5);
    CrossEntropy loss;
    at::Tensor input = torch::randn({2, 3, 4, 4});
    at::Tensor target = torch::randint(0, 2, {2, 4, 4}, torch::TensorOptions().dtype(torch::kInt64));
    model->setTrain();
    store.save(0, SnapshotPrecision::FP32);
    for (unsigned int epoch = 1; epoch <= 4; ++epoch)
    {
        model->trainStep(input, target, loss, optimizer);
        store.save(epoch, epoch == 4 ? SnapshotPrecision::FP16 : SnapshotPrecision::FP32);
    }

    check((listSnapshotEpochs(dir, "m1") == std::vector<unsigned int>{0, 1, 2, 3, 4}), "trajectory: スナップショットのエポックを並べる");
    check(listSnapshotEpochs(dir, "none").empty(), "trajectory: ないモデルは空");

    const WeightTrajectory whole = computeWeightTrajectory(dir, WeightAnalysisTarget{"m1", "", std::nullopt});
    check(whole.centerEpoch == 4, "trajectory: 既定の中心は最後のスナップショット");
    check(whole.points.size() == 5 && whole.points[4].x == 0.0, "trajectory: 点はエポックごと、中心は原点");
    std::uint64_t total = 0;
    for (const at::Tensor &p : model->parameters())
    {
        total += static_cast<std::uint64_t>(p.numel());
    }
    check(whole.parameterCount == total, "trajectory: モデル全体の要素数");
    check(whole.explainedVarianceRatio.size() == 3, "trajectory: 主成分 3 つの寄与率");

    const std::string conv2 = model->nodeTensorLayout()[2].nodeId;
    const WeightTrajectory node = computeWeightTrajectory(dir, WeightAnalysisTarget{"m1", conv2, 0u});
    check(node.parameterCount == 4 * 2 + 2, "trajectory: ノード 1 つ(conv2)の要素数");
    check(node.centerEpoch == 0 && node.points[0].x == 0.0, "trajectory: 中心のエポックを選べる");

    bool unknownNode = false;
    try
    {
        computeWeightTrajectory(dir, WeightAnalysisTarget{"m1", "no_such_node", std::nullopt});
    }
    catch (const WeightAnalysisPreconditionError &)
    {
        unknownNode = true;
    }
    check(unknownNode, "trajectory: パラメータのないノードは断る");

    bool missingEpoch = false;
    try
    {
        computeWeightTrajectory(dir, WeightAnalysisTarget{"m1", "", 7u});
    }
    catch (const WeightAnalysisPreconditionError &)
    {
        missingEpoch = true;
    }
    check(missingEpoch, "trajectory: ないエポックを中心にすると断る");

    bool noSnapshots = false;
    try
    {
        computeWeightTrajectory(dir, WeightAnalysisTarget{"none", "", std::nullopt});
    }
    catch (const WeightAnalysisPreconditionError &)
    {
        noSnapshots = true;
    }
    check(noSnapshots, "trajectory: スナップショットのないモデルは断る");

    std::filesystem::remove_all(dir);
}
}

int main()
{
    testPrincipalDirections();
    testFilterNormalizedDirection();
    testEvaluateLandscape();
    testTrajectoryFromSnapshots();
    if (failureCount > 0)
    {
        std::cout << failureCount << " test(s) failed" << std::endl;
        return 1;
    }
    std::cout << "All weight analysis tests passed" << std::endl;
    return 0;
}
