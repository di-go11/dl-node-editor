// CheckpointStore の save → load ラウンドトリップテスト。
//
// FakeCheckpointStore を使う best_checkpoint_test とは別に、実際の TorchModel +
// AdamOptimizer + torch::serialize を通し、
//   - モデル重みが復元されること
//   - optimizer の内部状態(Adam の exp_avg / exp_avg_sq / step)が復元されること
//   - epoch が復元されること
//   - loadFrom(任意パス) が使えること
//   - 存在しないファイルで例外を投げること
// を検証する。
//
// 生成される .pt は CHECKPOINT_TEST_DIR(= <repo>/tests/checkpoint_roundtrip_tmp、
// CMake から絶対パスで注入)に書き出し、テスト終了時に削除する。

#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "training/TrainingJob.hpp"
#include "training/infrastructure/serve/TrainingRuntimeConfig.hpp"
#include "training/application/impl/StartTrainingCommand.hpp"
#include "training/application/interfaces/ITrainingJobManager.hpp"
#include "training/entities/domain_objects/CheckpointMeta.hpp"
#include "training/entities/domain_objects/model_graph/layers/Conv2DSpec.hpp"
#include "training/entities/domain_objects/model_graph/NodeSpec.hpp"
#include "training/entities/domain_objects/model_graph/dag/GraphValidation.hpp"
#include "training/entities/domain_objects/model_graph/dag/ModelGraphBuilder.hpp"
#include "training/entities/domain_objects/model_graph/ModelGraph.hpp"
#include "training/infrastructure/torch_func/AdamOptimizer.hpp"
#include "training/infrastructure/torch_func/CrossEntropy.hpp"
#include "training/infrastructure/torch_func/TorchLayerBuilder.hpp"
#include "training/infrastructure/torch_model/TorchCheckpointArchive.hpp"
#include "checkpoint/infrastructure/torch/CheckpointStore.hpp"
using checkpoint::infrastructure::libtorch::CheckpointStore;
#include "training/infrastructure/torch_model/TorchModel.hpp"

#ifndef CHECKPOINT_TEST_DIR
#define CHECKPOINT_TEST_DIR "checkpoint_roundtrip_tmp"
#endif

namespace
{
// テストは常に CPU 上で実行する。
const ComputeDevice kTestDevice{ComputeDeviceType::Cpu, 0};

int failureCount = 0;

void check(bool condition, const std::string &message)
{
    std::cout << (condition ? "[PASS] " : "[FAIL] ") << message << std::endl;
    if (!condition)
    {
        ++failureCount;
    }
}

ModelGraph makeGraph(int numClasses)
{
    ModelGraphBuilder graph;
    Conv2DSpec conv;
    conv.inChannels = 3;
    conv.outChannels = numClasses;
    conv.kernelSize = 3;
    conv.stride = 1;
    conv.padding = 1;
    graph.add(NodeSpec{conv});
    return graph.build();
}

// TorchModel と、その parameters() を束ねた AdamOptimizer をまとめて構築する。
struct Bundle
{
    std::shared_ptr<TorchModel> model;
    std::shared_ptr<AdamOptimizer> optimizer;
    std::vector<at::Tensor> params; // model 内部と記憶域を共有するハンドル
};

Bundle makeBundle(const ModelGraph &graph, ILayerBuilder &builder, double lr)
{
    Bundle b;
    b.model = std::make_shared<TorchModel>(ValidatedModelGraph::create(graph), builder, kTestDevice, FloatPrecision::FP32);
    b.params = b.model->parameters();
    b.optimizer = std::make_shared<AdamOptimizer>(b.params, lr);
    return b;
}

void trainSteps(Bundle &b, at::Tensor &input, at::Tensor &target, int n)
{
    CrossEntropy loss;
    for (int i = 0; i < n; ++i)
    {
        b.model->trainStep(input, target, loss, *b.optimizer);
    }
}

std::vector<at::Tensor> snapshot(const std::vector<at::Tensor> &params)
{
    std::vector<at::Tensor> out;
    out.reserve(params.size());
    for (const auto &p : params)
    {
        out.push_back(p.detach().clone());
    }
    return out;
}

bool allClose(const std::vector<at::Tensor> &a, const std::vector<at::Tensor> &b, double tol = 1e-5)
{
    if (a.size() != b.size())
    {
        return false;
    }
    for (std::size_t i = 0; i < a.size(); ++i)
    {
        if (!torch::allclose(a[i], b[i], /*rtol=*/tol, /*atol=*/tol))
        {
            return false;
        }
    }
    return true;
}
} // namespace

int main()
{
    torch::manual_seed(0);

    const std::filesystem::path dir = CHECKPOINT_TEST_DIR;
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    const int numClasses = 2;
    const ModelGraph graph = makeGraph(numClasses);
    TorchLayerBuilder builder;

    at::Tensor input = torch::randn({1, 3, 4, 4});
    at::Tensor target = torch::randint(0, numClasses, {1, 4, 4}, torch::TensorOptions().dtype(torch::kInt64));

    // ---- source: 数ステップ学習 → 保存 ----
    Bundle src = makeBundle(graph, builder, 0.05);
    trainSteps(src, input, target, 4); // 重みと Adam の m/v/step が非自明になる
    const std::vector<at::Tensor> savedParams = snapshot(src.params);

    const unsigned int savedEpoch = 7;
    const double savedBestMetric = 0.7314; // 復元されるか確認するための識別可能な値
    {
        CheckpointStore store(src.model, src.optimizer, dir.string(), "roundtrip", graph);
        store.saveBest(CheckpointMeta{savedEpoch, savedBestMetric});
    }
    const std::filesystem::path ptPath = dir / "roundtrip_best.pt";
    check(std::filesystem::exists(ptPath), "saveBest が tests ディレクトリ配下に .pt を生成する");

    // ---- dest: 新規構築(別初期値)→ loadBest で復元 ----
    Bundle dst = makeBundle(graph, builder, 0.05);
    check(!allClose(src.params, dst.params), "復元前は初期値が異なる");

    CheckpointMeta loaded;
    {
        CheckpointStore store(dst.model, dst.optimizer, dir.string(), "roundtrip", graph);
        loaded = store.loadBest();
    }
    check(loaded.epoch == savedEpoch, "loadBest が保存時の epoch を返す");
    check(std::fabs(loaded.bestMetric - savedBestMetric) < 1e-9, "loadBest が保存時の bestMetric を返す");
    check(allClose(dst.params, savedParams), "loadBest 後、モデル重みが一致する");

    // ---- optimizer 状態の復元検証: 同一の追加ステップで挙動が一致するか ----
    // Adam の更新は step 数(bias correction)と exp_avg/exp_avg_sq に依存する。
    // これらが復元されていなければ、同じ勾配でも更新量がずれて重みが一致しなくなる。
    trainSteps(src, input, target, 1);
    trainSteps(dst, input, target, 1);
    check(allClose(src.params, dst.params),
          "復元後に同一ステップを踏むと一致する (Adam の exp_avg/exp_avg_sq/step が復元されている)");

    // ---- loadFrom(任意パス): dir/modelName に依らず読める ----
    Bundle dst2 = makeBundle(graph, builder, 0.05);
    CheckpointMeta fromPath;
    {
        CheckpointStore store(dst2.model, dst2.optimizer, "unused_dir", "unused_name", graph);
        fromPath = store.loadFrom(ptPath.string());
    }
    check(fromPath.epoch == savedEpoch, "loadFrom(任意パス) が epoch を返す");
    check(std::fabs(fromPath.bestMetric - savedBestMetric) < 1e-9, "loadFrom(任意パス) が bestMetric を返す");
    check(allClose(dst2.params, savedParams), "loadFrom(任意パス) 後、モデル重みが一致する");

    // ---- best / last のファイル分離: saveLast は _best.pt を壊さない ----
    Bundle other = makeBundle(graph, builder, 0.05);
    trainSteps(other, input, target, 2);
    const std::vector<at::Tensor> otherParams = snapshot(other.params);
    {
        CheckpointStore store(other.model, other.optimizer, dir.string(), "roundtrip", graph);
        store.saveLast(CheckpointMeta{20, 0.5});
    }
    check(std::filesystem::exists(dir / "roundtrip_last.pt"), "saveLast は _last.pt を生成する");
    check(std::filesystem::exists(ptPath), "saveLast 後も _best.pt は残っている");

    Bundle resumeBest = makeBundle(graph, builder, 0.05);
    Bundle resumeLast = makeBundle(graph, builder, 0.05);
    {
        CheckpointStore storeBest(resumeBest.model, resumeBest.optimizer, dir.string(), "roundtrip", graph);
        CheckpointStore storeLast(resumeLast.model, resumeLast.optimizer, dir.string(), "roundtrip", graph);
        const CheckpointMeta b = storeBest.loadBest();
        const CheckpointMeta l = storeLast.loadLast();
        check(b.epoch == savedEpoch, "loadBest は _best.pt(epoch 7)を読む");
        check(l.epoch == 20u, "loadLast は _last.pt(epoch 20)を読む");
    }
    check(allClose(resumeBest.params, savedParams), "loadBest は _best.pt の重みを復元する");
    check(allClose(resumeLast.params, otherParams), "loadLast は _last.pt の重みを復元する");

    // ---- 異常系: 存在しないファイル ----
    bool threw = false;
    try
    {
        Bundle d = makeBundle(graph, builder, 0.05);
        CheckpointStore store(d.model, d.optimizer, "unused_dir", "unused_name", graph);
        store.loadFrom((dir / "does_not_exist.pt").string());
    }
    catch (const std::runtime_error &)
    {
        threw = true;
    }
    check(threw, "loadFrom は存在しないファイルで std::runtime_error を投げる");

    // ---- 異常系: モデル構造(fingerprint)不一致 ----
    // roundtrip_best.pt は numClasses=2 の graph で保存されている。
    // 別構造(numClasses=3)の model/graph で読むと fingerprint 照合で弾かれる。
    {
        const ModelGraph otherGraph = makeGraph(numClasses + 1);
        Bundle mism = makeBundle(otherGraph, builder, 0.05);
        CheckpointStore store(mism.model, mism.optimizer, dir.string(), "roundtrip", otherGraph);
        bool mismThrew = false;
        try
        {
            store.loadBest();
        }
        catch (const std::runtime_error &)
        {
            mismThrew = true;
        }
        check(mismThrew, "loadBest はモデル構造が一致しない checkpoint で std::runtime_error を投げる");
    }

    // ---- 後方互換: fingerprint キーの無い旧形式 checkpoint は警告のみで読める ----
    {
        const std::filesystem::path legacyPath = dir / "legacy.pt";
        {
            // fingerprint を書かずに model/optimizer/epoch/best_metric だけの archive を作る。
            Bundle legacySrc = makeBundle(graph, builder, 0.05);
            trainSteps(legacySrc, input, target, 2);
            torch::serialize::OutputArchive archive;
            torch::serialize::OutputArchive modelArchive;
            TorchCheckpointWriter modelWriter(modelArchive);
            legacySrc.model->writeTo(modelWriter);
            archive.write("model", modelArchive);
            torch::serialize::OutputArchive optimArchive;
            TorchCheckpointWriter optimWriter(optimArchive);
            legacySrc.optimizer->writeTo(optimWriter);
            archive.write("optimizer", optimArchive);
            archive.write("epoch", torch::tensor(static_cast<int64_t>(3)));
            archive.write("best_metric", torch::tensor(0.25, torch::kFloat64));
            archive.save_to(legacyPath.string());
        }
        Bundle legacyDst = makeBundle(graph, builder, 0.05);
        CheckpointStore store(legacyDst.model, legacyDst.optimizer, "unused_dir", "unused_name", graph);
        bool legacyThrew = false;
        CheckpointMeta legacyMeta;
        try
        {
            legacyMeta = store.loadFrom(legacyPath.string());
        }
        catch (const std::runtime_error &)
        {
            legacyThrew = true;
        }
        check(!legacyThrew && legacyMeta.epoch == 3u,
              "fingerprint の無い旧形式 checkpoint は例外にならず読める(構造チェックはスキップ)");
    }

    // ---- 異常系: modelId が空のストアは作れない(全学習が同じファイルを共有してしまうため) ----
    {
        Bundle d = makeBundle(graph, builder, 0.05);
        bool emptyThrew = false;
        try
        {
            CheckpointStore store(d.model, d.optimizer, dir.string(), "", graph);
        }
        catch (const std::invalid_argument &)
        {
            emptyThrew = true;
        }
        check(emptyThrew, "CheckpointStore は modelId が空なら std::invalid_argument を投げる");
    }

    // ---- 学習開始前の確認(checkTrainingJobPreconditions) ----
    // roundtrip_last.pt は epoch 20(0 始まり)= 21 エポック学習済みとして保存されている。
    {
        TrainingRuntimeConfig runtime;
        runtime.checkpointOutputDirPath = dir.string();

        // 例外の種類を名前で返す。投げなければ "ok"。
        auto outcome = [&runtime](const StartTrainingCommand &command) -> std::string
        {
            try
            {
                checkTrainingJobPreconditions(runtime, command);
                return "ok";
            }
            catch (const TrainingPreconditionError &)
            {
                return "precondition";
            }
            catch (const ModelGraphMismatchError &)
            {
                return "mismatch";
            }
            catch (const std::invalid_argument &)
            {
                return "invalid";
            }
            catch (...)
            {
                return "other";
            }
        };
        auto makeCommand = [](const std::string &modelId, bool resume, unsigned int epochSize)
        {
            StartTrainingCommand c;
            c.modelId = modelId;
            c.resume = resume;
            c.epochSize = epochSize;
            // checkpoint のグラフ(Conv2D 3→2)は、クラス数と比べない分類タスクとして確かめる
            // (既定のセグメンテーション + Pascal VOC だと 21 クラスと比べて ModelGraphMismatchError になる)
            ImageSpec image;
            image.taskSpecs = ClassificationSpec{};
            c.dataSpec = image;
            return c;
        };

        check(outcome(makeCommand("", false, 30)) == "invalid", "事前確認: model_id が空なら invalid_argument");
        check(outcome(makeCommand("roundtrip", false, 1)) == "ok",
              "事前確認: resume = false なら _last.pt があっても読まない(エポック数も見ない)");
        check(outcome(makeCommand("no_such_model", false, 1)) == "ok",
              "事前確認: resume = false なら _last.pt がなくてもよい");
        check(outcome(makeCommand("no_such_model", true, 30)) == "precondition",
              "事前確認: resume = true で _last.pt がなければ TrainingPreconditionError");
        check(outcome(makeCommand("roundtrip", true, 22)) == "ok",
              "事前確認: resume = true で残りエポックがあれば通る(21 エポック済み / 合計 22)");
        {
            // 再開する checkpoint のグラフの出力(2 チャンネル)が、データセットのクラス数(VOC = 21)と合わない
            StartTrainingCommand mismatched = makeCommand("roundtrip", true, 22);
            mismatched.dataSpec = ImageSpec{}; // 既定 = セグメンテーション + Pascal VOC(21 クラス)
            check(outcome(mismatched) == "mismatch",
                  "事前確認: 再開する checkpoint のグラフがクラス数と合わなければ ModelGraphMismatchError");
        }
        check(outcome(makeCommand("roundtrip", true, 21)) == "precondition",
              "事前確認: 学習済みエポック数 == 合計エポック数なら TrainingPreconditionError(0 エポックで Completed にしない)");
        check(outcome(makeCommand("roundtrip", true, 5)) == "precondition",
              "事前確認: 学習済みエポック数 > 合計エポック数なら TrainingPreconditionError");

        // 壊れたファイルは「再開できない」として扱う(gRPC で UNKNOWN にしない)
        {
            std::ofstream broken(dir / "broken_last.pt", std::ios::binary);
            broken << "not a checkpoint";
        }
        check(outcome(makeCommand("broken", true, 30)) == "precondition",
              "事前確認: 読めない _last.pt は TrainingPreconditionError");
    }

    std::filesystem::remove_all(dir); // 後片付け

    if (failureCount == 0)
    {
        std::cout << "All checkpoint roundtrip tests passed." << std::endl;
        return 0;
    }
    std::cout << failureCount << " test(s) failed." << std::endl;
    return 1;
}
