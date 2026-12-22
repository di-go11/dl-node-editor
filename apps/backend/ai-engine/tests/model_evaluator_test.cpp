#include <cmath>
#include <cstdint>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <torch/torch.h>

#include "training/adapters/interfaces/IModel.hpp"
#include "training/adapters/interfaces/ILoss.hpp"
#include "training/application/interfaces/IDatasetRepository.hpp"
#include "training/entities/domain_objects/metrics/EpochMetrics.hpp"
#include "training/entities/domain_objects/TrainingBatch.hpp"
#include "training/entities/image/ImageData.hpp"
#include "training/entities/image/NormalizedImageData.hpp"
#include "training/infrastructure/torch_model/TorchModelEvaluator.hpp"

namespace
{
    template <class T>
    std::string toStringVec(const std::vector<T> &v)
    {
        std::ostringstream os;
        os << '[';
        for (std::size_t i = 0; i < v.size(); i++)
        {
            if (i > 0)
                os << ", ";
            os << v[i];
        }
        os << ']';
        return os.str();
    }

    int failureCount = 0;

    void check(bool condition, const std::string &message)
    {
        std::cout << (condition ? "[PASS] " : "[FAIL] ") << message << std::endl;
        if (!condition)
        {
            ++failureCount;
        }
    }

    void checkNear(double actual, double expected, const std::string &message, double tol = 1e-6)
    {
        check(std::fabs(actual - expected) <= tol, message +
                                                       " (expected " + std::to_string(expected) + ", got " + std::to_string(actual) + ")");
    }

    // 長さと各要素がすべて一致するか。std::vector の == は長さが違えば false を返し、範囲外を読まない
    void checkVector(const std::vector<int64_t> &actual, const std::vector<int64_t> &expected, const std::string &message)
    {
        check(actual == expected, message + " (expected " + toStringVec(expected) + ", got " + toStringVec(actual) + ")");
    }

    // 2クラス・2x2・バッチ1 の固定 prediction を返すだけのモデル。
    class FakeModel : public IModel
    {
    public:
        explicit FakeModel(torch::Tensor prediction) : _prediction(std::move(prediction)) {}

        at::Tensor forward(const at::Tensor & /*input*/) override { return _prediction; }
        at::Tensor trainStep(at::Tensor &, at::Tensor &, ILoss &, IOptimizer &) override
        {
            return torch::tensor(0.0);
        }
        std::vector<at::Tensor> parameters() const override { return {}; } // 評価テストでは未使用
        std::vector<at::Tensor> buffers() const override { return {}; }
        std::vector<NodeTensorLayout> nodeTensorLayout() const override { return {}; }
        void writeTo(ICheckpointWriter &) const override {}
        void readFrom(ICheckpointReader &) override {}
        void setTrain() override { ++setTrainCalls; }
        void setEval() override { ++setEvalCalls; }

        int setTrainCalls = 0;
        int setEvalCalls = 0;

    private:
        torch::Tensor _prediction;
    };

    // 常に 0.5 を返す loss。
    class FakeLoss : public ILoss
    {
    public:
        void lossOut(const at::Tensor &, const at::Tensor &, at::Tensor &output) override
        {
            output = torch::tensor(0.5);
        }
    };

    // バッチを1つだけ返すデータセット。
    class SingleBatchDataset : public IDatasetRepository
    {
    public:
        explicit SingleBatchDataset(TrainingBatch batch) : _batch(std::move(batch)) {}

        void reset() override { _consumed = false; }
        bool hasNext() const override { return !_consumed; }
        TrainingBatch getNextBatch() override
        {
            _consumed = true;
            return _batch;
        }
        std::size_t batchCount() const override { return 1; }

    private:
        TrainingBatch _batch;
        bool _consumed = false;
    };

    // target マスク(2x2, クラスID)から TrainingBatch を作る。入力画像の中身は評価結果に影響しない。
    TrainingBatch makeBatch(const std::vector<uint8_t> &targetMask)
    {
        TrainingBatch batch;

        NormalizedImageData input;
        input.shape = {2, 2, 2}; // C=2, H=2, W=2
        input.values.assign(2 * 2 * 2, 0.0f);
        batch.input.values.push_back(std::move(input));
        batch.input.num_samples = 1;

        batch.target.values.emplace_back(std::vector<size_t>{1, 2, 2}, targetMask);
        batch.target.num_samples = 1;

        return batch;
    }

    // [1,2,2,2] の prediction を作る。channel 次元の argmax が predictedMask になる。
    torch::Tensor makePrediction(const std::vector<int64_t> &predictedMask, int64_t numClasses = 2)
    {
        torch::Tensor logits = torch::zeros({1, numClasses, 2, 2});
        for (int64_t p = 0; p < 4; ++p)
        {
            const int64_t y = p / 2;
            const int64_t x = p % 2;
            logits[0][predictedMask[p]][y][x] = 1.0;
        }
        return logits;
    }
} // namespace

int main()
{
    const std::vector<uint8_t> target = {0, 1, 1, 0};

    // ---------- 完全一致: accuracy=1, mIoU=1 ----------
    {
        FakeModel model(makePrediction({0, 1, 1, 0}));
        FakeLoss loss;
        SingleBatchDataset dataset(makeBatch(target));
        TorchModelEvaluator evaluator(model, loss, /*numClasses=*/2, SegmentationSpec{});

        EpochMetrics metrics = evaluator.evaluate(dataset);
        const auto &seg = std::get<SegmentationMetricsConfig>(metrics.taskMetrics);

        checkNear(seg.pixelAccuracy, 1.0, "perfect: pixelAccuracy == 1.0");
        checkNear(seg.meanIoU, 1.0, "perfect: meanIoU == 1.0");
        checkNear(seg.fwIoU, 1.0, "perfect: fwIoU == 1.0");
        checkNear(seg.meanClassAccuracy, 1.0, "perfect: meanClassAccuracy == 1.0");
        checkNear(metrics.loss, 0.5, "perfect: loss == 0.5");
        // 行 = 正解、列 = 予測(行優先)。対角だけに 2 画素ずつ
        checkVector(seg.confusionMatrix, {2, 0,
                                          0, 2},
                    "perfect: confusionMatrix");
        check(seg.perClassIoU.size() == 2, "perfect: perClassIoU に 2 クラス分");
        check(model.setEvalCalls == 1, "perfect: setEval が1回呼ばれる");
        check(model.setTrainCalls == 1, "perfect: 評価後に setTrain へ戻す");
    }

    // ---------- 全画素をクラス0(背景)と予測: accuracy=0.5, mIoU=0(背景を除くため) ----------
    {
        FakeModel model(makePrediction({0, 0, 0, 0}));
        FakeLoss loss;
        SingleBatchDataset dataset(makeBatch(target));
        TorchModelEvaluator evaluator(model, loss, /*numClasses=*/2, SegmentationSpec{});

        EpochMetrics metrics = evaluator.evaluate(dataset);
        const auto &seg = std::get<SegmentationMetricsConfig>(metrics.taskMetrics);

        // class0: TP=2, FP=2, FN=0 -> IoU=0.5 / class1: TP=0, FN=2 -> IoU=0
        checkNear(seg.pixelAccuracy, 0.5, "all-zero: pixelAccuracy == 0.5");
        checkNear(seg.perClassIoU[0], 0.5, "all-zero: class0 IoU == 0.5");
        checkNear(seg.perClassIoU[1], 0.0, "all-zero: class1 IoU == 0.0");
        // meanIoU は背景(class0)を除くので class1 の IoU だけの平均
        checkNear(seg.meanIoU, 0.0, "all-zero: meanIoU == 0.0(背景を除く)");
        // 出現頻度は class0 / class1 とも 0.5 -> 0.5*0.5 + 0.5*0 = 0.25
        checkNear(seg.fwIoU, 0.25, "all-zero: fwIoU == 0.25");
        // class0 の accuracy=2/2, class1 の accuracy=0/2 -> 平均 0.5
        checkNear(seg.meanClassAccuracy, 0.5, "all-zero: meanClassAccuracy == 0.5");
        // 正解 1 の 2 画素が、予測 0 の列に入る
        checkVector(seg.confusionMatrix, {2, 0,
                                          2, 0},
                    "all-zero: confusionMatrix");
    }

    // ---------- 3クラス: 背景を除いた meanIoU・fwIoU・meanClassAccuracy ----------
    {
        // target {0,1,2,2} に対して {0,1,1,2} と予測(class2 の1画素を class1 と誤る)
        FakeModel model(makePrediction({0, 1, 1, 2}, /*numClasses=*/3));
        FakeLoss loss;
        SingleBatchDataset dataset(makeBatch({0, 1, 2, 2}));
        TorchModelEvaluator evaluator(model, loss, /*numClasses=*/3, SegmentationSpec{});

        EpochMetrics metrics = evaluator.evaluate(dataset);
        const auto &seg = std::get<SegmentationMetricsConfig>(metrics.taskMetrics);

        // class0: TP=1, FP=0, FN=0 -> IoU=1 / class1: TP=1, FP=1 -> IoU=0.5 / class2: TP=1, FN=1 -> IoU=0.5
        checkNear(seg.pixelAccuracy, 0.75, "3class: pixelAccuracy == 0.75");
        checkNear(seg.perClassIoU[0], 1.0, "3class: class0 IoU == 1.0");
        checkNear(seg.perClassIoU[1], 0.5, "3class: class1 IoU == 0.5");
        checkNear(seg.perClassIoU[2], 0.5, "3class: class2 IoU == 0.5");
        // 背景を含めると (1+0.5+0.5)/3 になるが、除くので (0.5+0.5)/2
        checkNear(seg.meanIoU, 0.5, "3class: meanIoU == 0.5(背景を除く)");
        // 出現頻度 0.25 / 0.25 / 0.5 -> 0.25*1 + 0.25*0.5 + 0.5*0.5 = 0.625
        checkNear(seg.fwIoU, 0.625, "3class: fwIoU == 0.625");
        // accuracy 1 / 1 / 0.5 -> 平均 2.5/3
        checkNear(seg.meanClassAccuracy, 2.5 / 3.0, "3class: meanClassAccuracy == 0.8333");
        // 正解 2 の 1 画素を予測 1 と誤る -> [2][1] = 1。行と列の向き(正解 × 予測)を確かめる
        checkVector(seg.confusionMatrix, {1, 0, 0,
                                          0, 1, 0,
                                          0, 1, 1},
                    "3class: confusionMatrix");
    }

    // ---------- ignore_index(255): Letterbox 余白の扱い ----------
    // 実データでは Letterbox リサイズがマスク余白を 255 で埋める。この値のピクセルが
    // 混同行列のインデックス(target*C+pred)をはみ出させ、以前は評価が
    // "shape '[2, 2]' is invalid for input of size N" で落ちていた。
    {
        // 2x2 のうち左上だけ 255(無視)。残り3画素は {1,1,0}。
        const std::vector<uint8_t> maskedTarget = {255, 1, 1, 0};
        FakeModel model(makePrediction({0, 1, 1, 0})); // 有効3画素は全て正解、無視画素の予測は 0
        FakeLoss loss;
        SingleBatchDataset dataset(makeBatch(maskedTarget));
        TorchModelEvaluator evaluator(model, loss, /*numClasses=*/2, SegmentationSpec{/*ignoreIndex=*/255});

        EpochMetrics metrics = evaluator.evaluate(dataset);
        const auto &seg = std::get<SegmentationMetricsConfig>(metrics.taskMetrics);

        checkNear(seg.pixelAccuracy, 1.0, "ignore: 無視画素を除けば accuracy == 1.0(落ちない)");
        checkNear(seg.meanIoU, 1.0, "ignore: 無視画素を除けば mIoU == 1.0");
        checkNear(metrics.loss, 0.5, "ignore: loss は FakeLoss の 0.5");
        // 無視画素(予測 0)は数えない。数えると [0][0] が 2 になる
        checkVector(seg.confusionMatrix, {1, 0,
                                          0, 2},
                    "ignore: confusionMatrix に無視画素を含めない");
    }

    // ---------- 全画素が ignore_index: 0 除算せず 0 を返す ----------
    {
        FakeModel model(makePrediction({0, 0, 0, 0}));
        FakeLoss loss;
        SingleBatchDataset dataset(makeBatch({255, 255, 255, 255}));
        TorchModelEvaluator evaluator(model, loss, /*numClasses=*/2, SegmentationSpec{/*ignoreIndex=*/255});

        EpochMetrics metrics = evaluator.evaluate(dataset);
        const auto &seg = std::get<SegmentationMetricsConfig>(metrics.taskMetrics);

        checkNear(seg.pixelAccuracy, 0.0, "all-ignore: pixelAccuracy == 0.0");
        checkNear(metrics.loss, 0.0, "all-ignore: loss == 0.0");
        checkNear(seg.meanIoU, 0.0, "all-ignore: meanIoU == 0.0");
        checkNear(seg.fwIoU, 0.0, "all-ignore: fwIoU == 0.0");
        checkNear(seg.meanClassAccuracy, 0.0, "all-ignore: meanClassAccuracy == 0.0");
        // 数える画素がなくても、C×C の 0 で返す(空にしない)
        checkVector(seg.confusionMatrix, {0, 0,
                                          0, 0},
                    "all-ignore: confusionMatrix は全て 0");
    }

    if (failureCount == 0)
    {
        std::cout << "All model evaluator tests passed." << std::endl;
        return 0;
    }
    std::cout << failureCount << " test(s) failed." << std::endl;
    return 1;
}
