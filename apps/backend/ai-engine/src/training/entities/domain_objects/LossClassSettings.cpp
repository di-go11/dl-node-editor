#include "training/entities/domain_objects/LossClassSettings.hpp"

#include "training/entities/utils/Overloaded.hpp"

#include <cmath>
#include <set>
#include <sstream>
#include <variant>

namespace
{
    // std::to_string(double) は 0.500000 のように桁が多いので、短い表記にする
    std::string formatValue(const double v)
    {
        std::ostringstream out;
        out << v;
        return out.str();
    }

    // 重み・α の一覧の値の範囲。maxValue は上限(重みは上限なし)
    void checkClassValues(const std::vector<double> &values, const std::string &name, const double maxValue,
                          std::vector<std::string> &errors)
    {
        if (values.empty())
        {
            return;
        }
        bool anyPositive = false;
        for (size_t i = 0; i < values.size(); ++i)
        {
            const double v = values[i];
            if (!std::isfinite(v) || v < 0.0 || v > maxValue)
            {
                errors.push_back(name + " のクラス ID " + std::to_string(i) + " の値(" + formatValue(v) + ")が範囲外です");
            }
            else if (v > 0.0)
            {
                anyPositive = true;
            }
        }
        if (!anyPositive)
        {
            errors.push_back(name + " は少なくとも 1 つを 0 より大きくしてください");
        }
    }

    void checkExcludedUnique(const std::vector<uint32_t> &excluded, std::vector<std::string> &errors)
    {
        const std::set<uint32_t> unique(excluded.begin(), excluded.end());
        if (unique.size() != excluded.size())
        {
            errors.push_back("excluded_classes に同じクラス ID が重なっています");
        }
    }

    void checkCount(const std::vector<double> &values, const std::string &name, const int numClasses,
                    std::vector<std::string> &errors)
    {
        if (!values.empty() && values.size() != static_cast<size_t>(numClasses))
        {
            errors.push_back(name + " の数(" + std::to_string(values.size()) + ")が、クラス数(" +
                             std::to_string(numClasses) + ")と一致しません");
        }
    }

    void checkExcludedRange(const std::vector<uint32_t> &excluded, const int numClasses,
                            std::vector<std::string> &errors)
    {
        for (const uint32_t id : excluded)
        {
            if (id >= static_cast<uint32_t>(numClasses))
            {
                errors.push_back("excluded_classes のクラス ID(" + std::to_string(id) + ")が、クラス数(" +
                                 std::to_string(numClasses) + ")の範囲外です");
            }
        }
        const std::set<uint32_t> unique(excluded.begin(), excluded.end());
        if (numClasses > 0 && unique.size() >= static_cast<size_t>(numClasses))
        {
            errors.push_back("excluded_classes で全部のクラスを外すことはできません");
        }
    }
} // namespace

std::vector<std::string> lossClassValueErrors(const LossConfig &config)
{
    std::vector<std::string> errors;
    std::visit(Overloaded{
                   [&](const CrossEntropyConfig &c)
                   { checkClassValues(c.classWeights, "class_weights", HUGE_VAL, errors); },
                   [&](const DiceLossConfig &c) { checkExcludedUnique(c.excludedClasses, errors); },
                   [&](const FocalLossConfig &c) { checkClassValues(c.classAlpha, "class_alpha", 1.0, errors); },
                   [&](const ComboLossConfig &c) { checkExcludedUnique(c.excludedClasses, errors); },
                   [](const auto &) {},
               },
               config);
    return errors;
}

std::vector<std::string> lossClassCountErrors(const LossConfig &config, const int numClasses)
{
    std::vector<std::string> errors;
    std::visit(Overloaded{
                   [&](const CrossEntropyConfig &c) { checkCount(c.classWeights, "class_weights", numClasses, errors); },
                   [&](const DiceLossConfig &c) { checkExcludedRange(c.excludedClasses, numClasses, errors); },
                   [&](const FocalLossConfig &c) { checkCount(c.classAlpha, "class_alpha", numClasses, errors); },
                   [&](const ComboLossConfig &c) { checkExcludedRange(c.excludedClasses, numClasses, errors); },
                   [](const auto &) {},
               },
               config);
    return errors;
}
