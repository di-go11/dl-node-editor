// DiceLoss(infrastructure/torch_func/DiceLoss)の数値的な妥当性テスト。
//
//   - 完全一致の予測(one-hot)で loss == 0 になること
//   - 完全不一致の予測で loss がほぼ 1 に近いこと
//   - ignore_index を持つ画素が、予測が外れていても loss に寄与しないこと
//
// GUI からの activation 選択を前提にした設計のため、DiceLoss::lossOut に渡す
// predicted は「既に softmax 済みの確率」であるとして、テストでも one_hot で
// 直接それを模擬する(Softmax 自体のテストはここでは行わない)。

#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

#include <torch/torch.h>

#include "training/infrastructure/torch_func/BoundaryLoss.hpp"
#include "training/infrastructure/torch_func/ComboLoss.hpp"
#include "training/infrastructure/torch_func/CrossEntropy.hpp"
#include "training/infrastructure/torch_func/DiceLoss.hpp"
#include "training/infrastructure/torch_func/FocalLoss.hpp"

namespace
{
int failureCount = 0;

void check(bool condition, const std::string &message)
{
    std::cout << (condition ? "[PASS] " : "[FAIL] ") << message << std::endl;
    if (!condition)
    {
        ++failureCount;
    }
}

void checkNear(double actual, double expected, const std::string &message, double tol = 1e-5)
{
    check(std::fabs(actual - expected) <= tol,
          message + " (expected " + std::to_string(expected) + ", got " + std::to_string(actual) + ")");
}

namespace F = torch::nn::functional;

// target([N,H,W] int64) を one-hot の確率テンソル([N,C,H,W] float)に変換する。
// 「Softmax 済みの完全に自信のある予測」を模擬するために使う。
at::Tensor probsFromTarget(const at::Tensor &target, int numClasses)
{
    return F::one_hot(target, numClasses).permute({0, 3, 1, 2}).to(torch::kFloat32);
}
} // namespace

int main()
{
    constexpr int numClasses = 2;

    // ---- 1. 完全一致の予測 -> loss == 0 ----
    {
        at::Tensor target = torch::tensor({{{0, 1}, {1, 0}}}, torch::kInt64); // [1,2,2]
        at::Tensor predicted = probsFromTarget(target, numClasses);            // [1,2,2,2]

        DiceLoss loss(numClasses);
        at::Tensor output;
        loss.lossOut(predicted, target, output);

        checkNear(output.item<double>(), 0.0, "完全一致の予測で loss == 0");
    }

    // ---- 2. 完全不一致の予測 -> loss がほぼ 1 ----
    {
        at::Tensor target = torch::zeros({1, 4, 4}, torch::kInt64); // 全画素クラス0
        at::Tensor wrongTarget = torch::ones({1, 4, 4}, torch::kInt64); // 予測は全画素クラス1
        at::Tensor predicted = probsFromTarget(wrongTarget, numClasses);

        DiceLoss loss(numClasses);
        at::Tensor output;
        loss.lossOut(predicted, target, output);

        const double lossValue = output.item<double>();
        check(lossValue > 0.9, "完全不一致の予測で loss がほぼ1 (got " + std::to_string(lossValue) + ")");
    }

    // ---- 3. ignore_index の画素は、予測が外れていても loss に寄与しない ----
    {
        constexpr int64_t ignoreIndex = 255;

        at::Tensor target = torch::tensor({{{0, 1}, {1, 0}}}, torch::kInt64); // [1,2,2] 正解
        at::Tensor targetWithIgnore = target.clone();
        targetWithIgnore.index_put_({0, 0, 0}, ignoreIndex); // 左上を ignore_index に

        // predicted は「正解と完全一致」をベースにしつつ、ignore_index にした
        // 画素(左上)だけわざと外す(one_hot する前の target を反転させる)。
        at::Tensor predictedTarget = target.clone();
        predictedTarget.index_put_({0, 0, 0}, 1 - target.index({0, 0, 0}).item<int64_t>());
        at::Tensor predicted = probsFromTarget(predictedTarget, numClasses);

        DiceLoss loss(numClasses, ignoreIndex);
        at::Tensor output;
        loss.lossOut(predicted, targetWithIgnore, output);

        // ignore_index の画素を除けば残りは全部一致しているはずなので、
        // ケース1と同じく loss == 0 になるはず(外れた画素がマスクされていれば)。
        checkNear(output.item<double>(), 0.0,
                  "ignore_index の画素(予測が外れている)が loss に影響しない");
    }

    // ==== FocalLoss ====

    // ---- 4. 手計算した値と一致するか(1画素、gamma=2, alpha=1) ----
    // pt = 0.9 (正解クラスの確率) のとき:
    //   loss = -alpha * (1-pt)^gamma * log(pt) = -1 * 0.01 * log(0.9) ≈ 0.0010536
    {
        at::Tensor predicted = torch::tensor({0.9f, 0.1f}).reshape({1, 2, 1, 1});
        at::Tensor target = torch::zeros({1, 1, 1}, torch::kInt64); // 正解はクラス0

        FocalLoss loss(numClasses, /*gamma=*/2.0, /*alpha=*/1.0);
        at::Tensor output;
        loss.lossOut(predicted, target, output);

        const double expected = -1.0 * std::pow(1.0 - 0.9, 2.0) * std::log(0.9);
        checkNear(output.item<double>(), expected, "手計算(pt=0.9, gamma=2, alpha=1)と一致");
    }

    // ---- 5. gamma=0 は (alpha 付き)Cross Entropy と一致する ----
    // loss = -alpha * log(pt)
    {
        at::Tensor predicted = torch::tensor({0.7f, 0.3f}).reshape({1, 2, 1, 1});
        at::Tensor target = torch::zeros({1, 1, 1}, torch::kInt64);

        FocalLoss loss(numClasses, /*gamma=*/0.0, /*alpha=*/1.0);
        at::Tensor output;
        loss.lossOut(predicted, target, output);

        const double expected = -std::log(0.7);
        checkNear(output.item<double>(), expected, "gamma=0 で Cross Entropy と一致(pt=0.7)");
    }

    // ---- 6. 完全一致の予測(pt=1) -> loss == 0 ----
    {
        at::Tensor target = torch::tensor({{{0, 1}, {1, 0}}}, torch::kInt64);
        at::Tensor predicted = probsFromTarget(target, numClasses);

        FocalLoss loss(numClasses, 2.0, 1.0);
        at::Tensor output;
        loss.lossOut(predicted, target, output);

        checkNear(output.item<double>(), 0.0, "FocalLoss: 完全一致の予測で loss == 0");
    }

    // ---- 7. ignore_index の画素は、予測が外れていても loss に寄与しない ----
    {
        constexpr int64_t ignoreIndex = 255;

        at::Tensor target = torch::tensor({{{0, 1}, {1, 0}}}, torch::kInt64);
        at::Tensor targetWithIgnore = target.clone();
        targetWithIgnore.index_put_({0, 0, 0}, ignoreIndex);

        at::Tensor predictedTarget = target.clone();
        predictedTarget.index_put_({0, 0, 0}, 1 - target.index({0, 0, 0}).item<int64_t>());
        at::Tensor predicted = probsFromTarget(predictedTarget, numClasses);

        FocalLoss loss(numClasses, 2.0, 1.0, ignoreIndex);
        at::Tensor output;
        loss.lossOut(predicted, targetWithIgnore, output);

        checkNear(output.item<double>(), 0.0,
                  "FocalLoss: ignore_index の画素(予測が外れている)が loss に影響しない");
    }

    // ==== ComboLoss ====
    // alpha * CrossEntropy(=FocalLoss(gamma=0,alpha=1)) + (1-alpha) * DiceLoss の
    // 加重和になっていることを確認する(数式は個別にテスト済みなので、ここでは
    // 「正しく合成できているか」だけを見る)。

    // ---- 8. 完全一致の予測 -> loss == 0(CE項・Dice項ともに0) ----
    {
        at::Tensor target = torch::tensor({{{0, 1}, {1, 0}}}, torch::kInt64);
        at::Tensor predicted = probsFromTarget(target, numClasses);

        ComboLoss loss(numClasses);
        at::Tensor output;
        loss.lossOut(predicted, target, output);

        checkNear(output.item<double>(), 0.0, "ComboLoss: 完全一致の予測で loss == 0");
    }

    // ---- 9. alpha=1.0 のとき、FocalLoss(gamma=0,alpha=1)単体と一致する ----
    {
        at::Tensor target = torch::zeros({1, 4, 4}, torch::kInt64);
        at::Tensor wrongTarget = torch::ones({1, 4, 4}, torch::kInt64);
        at::Tensor predicted = probsFromTarget(wrongTarget, numClasses);

        ComboLoss combo(numClasses, /*alpha=*/1.0);
        at::Tensor comboOutput;
        combo.lossOut(predicted, target, comboOutput);

        FocalLoss ce(numClasses, /*gamma=*/0.0, /*alpha=*/1.0);
        at::Tensor ceOutput;
        ce.lossOut(predicted, target, ceOutput);

        checkNear(comboOutput.item<double>(), ceOutput.item<double>(),
                   "ComboLoss: alpha=1.0 で CrossEntropy(FocalLoss gamma=0)単体と一致");
    }

    // ---- 10. alpha=0.0 のとき、DiceLoss単体と一致する ----
    {
        at::Tensor target = torch::zeros({1, 4, 4}, torch::kInt64);
        at::Tensor wrongTarget = torch::ones({1, 4, 4}, torch::kInt64);
        at::Tensor predicted = probsFromTarget(wrongTarget, numClasses);

        ComboLoss combo(numClasses, /*alpha=*/0.0);
        at::Tensor comboOutput;
        combo.lossOut(predicted, target, comboOutput);

        DiceLoss dice(numClasses);
        at::Tensor diceOutput;
        dice.lossOut(predicted, target, diceOutput);

        checkNear(comboOutput.item<double>(), diceOutput.item<double>(),
                   "ComboLoss: alpha=0.0 で DiceLoss単体と一致");
    }

    // ==== BoundaryLoss ====
    // 距離マップの厳密値は distance transform の実装依存になるため、手計算値との
    // 一致ではなく「正解に近い予測の方が、外れた予測より loss が小さい」という
    // 単調性と、ignore_index マスクの効果を確認する。

    // ---- 11. 正解に一致する予測は、反転させた(完全に外れた)予測より loss が小さい ----
    {
        // 左半分(列0,1)がクラス0、右半分(列2,3)がクラス1という、境界が明確なターゲット。
        at::Tensor target = torch::tensor(
            {{{0, 0, 1, 1}, {0, 0, 1, 1}, {0, 0, 1, 1}, {0, 0, 1, 1}}}, torch::kInt64); // [1,4,4]
        at::Tensor wrongTarget = 1 - target;

        at::Tensor predictedCorrect = probsFromTarget(target, numClasses);
        at::Tensor predictedWrong = probsFromTarget(wrongTarget, numClasses);

        BoundaryLoss loss(numClasses);
        at::Tensor outputCorrect;
        loss.lossOut(predictedCorrect, target, outputCorrect);
        at::Tensor outputWrong;
        loss.lossOut(predictedWrong, target, outputWrong);

        check(outputCorrect.item<double>() < outputWrong.item<double>(),
              "BoundaryLoss: 正解一致の予測の方が反転予測より loss が小さい (correct=" +
                  std::to_string(outputCorrect.item<double>()) + ", wrong=" +
                  std::to_string(outputWrong.item<double>()) + ")");
    }

    // ---- 12. ignore_index の画素は、予測がどうであれ loss に影響しない ----
    {
        constexpr int64_t ignoreIndex = 255;

        at::Tensor target = torch::tensor(
            {{{0, 0, 1, 1}, {0, 0, 1, 1}, {0, 0, 1, 1}, {0, 0, 1, 1}}}, torch::kInt64);
        at::Tensor targetWithIgnore = target.clone();
        targetWithIgnore.index_put_({0, 0, 0}, ignoreIndex); // 左上を ignore_index に

        at::Tensor predictedA = probsFromTarget(target, numClasses);
        at::Tensor predictedB = predictedA.clone();
        // ignore_index にした画素の予測だけを変える(他の画素は predictedA と同じ)。
        predictedB.index_put_({0, torch::indexing::Slice(), 0, 0},
                               probsFromTarget(1 - target, numClasses).index({0, torch::indexing::Slice(), 0, 0}));

        BoundaryLoss loss(numClasses, ignoreIndex);
        at::Tensor outputA;
        loss.lossOut(predictedA, targetWithIgnore, outputA);
        at::Tensor outputB;
        loss.lossOut(predictedB, targetWithIgnore, outputB);

        checkNear(outputA.item<double>(), outputB.item<double>(),
                   "BoundaryLoss: ignore_index の画素の予測差が loss に影響しない");
    }

    // ---- クラスごとの値(docs/issues/2026-12-23/損失のクラスごとの重みと除外.md) ----

    // CrossEntropy: 重みがすべて 1 なら、重みなしと同じ値
    {
        torch::manual_seed(0);
        at::Tensor logits = torch::randn({2, 3, 4, 4});
        at::Tensor target = torch::randint(0, 3, {2, 4, 4}, torch::kInt64);
        target.index_put_({0, 0, 0}, 255);

        at::Tensor plain;
        CrossEntropy(255).lossOut(logits, target, plain);
        at::Tensor ones;
        CrossEntropy(255, {1.0, 1.0, 1.0}).lossOut(logits, target, ones);
        checkNear(ones.item<double>(), plain.item<double>(), "CrossEntropy: 重みがすべて 1 なら重みなしと同じ");
    }

    // CrossEntropy: 背景の重み 0 なら、物体の画素だけの平均になる
    {
        torch::manual_seed(1);
        at::Tensor logits = torch::randn({1, 2, 2, 2});
        at::Tensor target = torch::tensor({{{0, 0}, {0, 1}}}, torch::kInt64);

        at::Tensor weighted;
        CrossEntropy(255, {0.0, 1.0}).lossOut(logits, target, weighted);

        // 物体(クラス 1)の画素は 1 つだけなので、その画素の -log softmax が答え
        const double expected = -F::log_softmax(logits, F::LogSoftmaxFuncOptions(1))
                                     .index({0, 1, 1, 1})
                                     .item<double>();
        checkNear(weighted.item<double>(), expected, "CrossEntropy: 背景の重み 0 なら物体の画素だけの平均");
    }

    // CrossEntropy: 重み 0 のクラスしかないバッチでも NaN にならず、勾配も有限
    {
        at::Tensor logits = torch::randn({1, 2, 2, 2}).requires_grad_(true);
        at::Tensor target = torch::zeros({1, 2, 2}, torch::kInt64); // 全部背景
        at::Tensor out;
        CrossEntropy(255, {0.0, 1.0}).lossOut(logits, target, out);
        out.backward();
        check(out.item<double>() == 0.0, "CrossEntropy: 重み 0 のクラスだけのバッチは損失 0");
        check(torch::isfinite(logits.grad()).all().item<bool>(), "CrossEntropy: そのときの勾配が有限");
    }

    // CrossEntropy: 重みの数が予測のクラス数と違えば例外
    {
        bool thrown = false;
        try
        {
            at::Tensor out;
            CrossEntropy(255, {1.0, 1.0}).lossOut(torch::randn({1, 3, 2, 2}), torch::zeros({1, 2, 2}, torch::kInt64), out);
        }
        catch (const std::invalid_argument &)
        {
            thrown = true;
        }
        check(thrown, "CrossEntropy: 重みの数がクラス数と違えば例外");
    }

    // Dice: 平均から外したクラスは損失に入らない
    //   正解 {{0,0},{0,1}}、予測は全部背景。
    //   クラス 0 の Dice = (2·3 + 1) / (4 + 3 + 1) = 0.875、クラス 1 の Dice = (0 + 1) / (0 + 1 + 1) = 0.5
    {
        at::Tensor target = torch::tensor({{{0, 0}, {0, 1}}}, torch::kInt64);
        at::Tensor predicted = probsFromTarget(torch::zeros({1, 2, 2}, torch::kInt64), 2);

        at::Tensor all;
        DiceLoss(2).lossOut(predicted, target, all);
        checkNear(all.item<double>(), 1.0 - (0.875 + 0.5) / 2.0, "Dice: 外さなければ全クラスの平均");

        at::Tensor withoutBackground;
        DiceLoss(2, 255, {0}).lossOut(predicted, target, withoutBackground);
        checkNear(withoutBackground.item<double>(), 1.0 - 0.5, "Dice: 背景を外すと物体のクラスだけの平均");

        // Combo(alpha = 0 は Dice だけ)にも同じ除外が効く
        at::Tensor combo;
        ComboLoss(2, 0.0, 255, {0}).lossOut(predicted, target, combo);
        checkNear(combo.item<double>(), 1.0 - 0.5, "Combo: Dice 項に除外が効く");
    }

    // Dice: 全部のクラスを外す・範囲外の ID は例外
    {
        bool allThrown = false;
        try
        {
            DiceLoss(2, 255, {0, 1});
        }
        catch (const std::invalid_argument &)
        {
            allThrown = true;
        }
        check(allThrown, "Dice: 全部のクラスは外せない");

        bool rangeThrown = false;
        try
        {
            DiceLoss(2, 255, {2});
        }
        catch (const std::invalid_argument &)
        {
            rangeThrown = true;
        }
        check(rangeThrown, "Dice: 範囲外のクラス ID は例外");
    }

    // Focal: クラスごとの α
    //   予測は 0.5 / 0.5、γ = 0 なので、画素ごとの値は α·(-log 0.5)。正解 {{0,0},{0,1}}(4 画素)
    {
        at::Tensor target = torch::tensor({{{0, 0}, {0, 1}}}, torch::kInt64);
        at::Tensor predicted = torch::full({1, 2, 2, 2}, 0.5);
        const double nll = -std::log(0.5);

        at::Tensor same;
        FocalLoss(2, 0.0, 0.25, 255, {0.25, 0.25}).lossOut(predicted, target, same);
        checkNear(same.item<double>(), 0.25 * nll, "Focal: クラスごとの α がすべて同じなら全体の α と同じ");

        at::Tensor perClass;
        FocalLoss(2, 0.0, 0.25, 255, {0.0, 1.0}).lossOut(predicted, target, perClass);
        checkNear(perClass.item<double>(), nll / 4.0, "Focal: 背景の α 0 なら物体の画素だけが寄与する(有効画素数で割る)");

        bool thrown = false;
        try
        {
            FocalLoss(3, 0.0, 0.25, 255, {0.5, 0.5});
        }
        catch (const std::invalid_argument &)
        {
            thrown = true;
        }
        check(thrown, "Focal: α の数がクラス数と違えば例外");
    }

    if (failureCount == 0)
    {
        std::cout << "All loss function tests passed." << std::endl;
        return 0;
    }
    std::cout << failureCount << " test(s) failed." << std::endl;
    return 1;
}
