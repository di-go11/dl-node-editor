#include "training/infrastructure/torch_model/stats/ModelStatsCollector.hpp"

#include "training/adapters/interfaces/IModel.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <utility>

namespace
{
    // 0 で割る・値が NaN になる場合は nullopt
    std::optional<double> safeRatio(double numerator, double denominator)
    {
        if (denominator <= 0.0 || !std::isfinite(denominator))
        {
            return std::nullopt;
        }
        return numerator / denominator;
    }

    // CPU・fp32 の複製。CPU 上のテンソルでも必ず新しい記憶域にする(モデルの重みと共有しない)
    at::Tensor cpuFloatCopy(const at::Tensor &t)
    {
        return t.detach().to(torch::kCPU, torch::kFloat32, /*non_blocking=*/false, /*copy=*/true);
    }

    // テンソル 1 つについて、GPU(モデルのある device)の上で求める値の並び(表の列)。
    // CPU に写すのはエポックの終わりに表ごと 1 回だけにする(テンソルごとに .item() で同期しない)
    enum Slot : std::int64_t
    {
        kSumSq,      // Σx²
        kSum,        // Σx
        kMin,
        kMax,
        kNearZero,   // |x| < 1e-3 の個数
        kVariance,   // 母分散
        kInitDiffSq, // Σ(x − x₀)²
        kInitSq,     // Σx₀²
        kInitDot,    // Σx·x₀
        kPrevDiffSq, // Σ(x − x_prev)²
        kPrevSq,     // Σx_prev²
        kSlotCount,
    };

    // 1 つのテンソルの記録(パラメータか buffer)。device の上の計算結果を持ち、CPU に読み出した後で要約に変える
    struct TensorItem
    {
        std::string nodeId;
        std::string name;
        bool isBuffer = false;
        std::vector<std::int64_t> shape;
        std::int64_t numel = 0;
        std::optional<ChannelReduction> reduction; // チャネルのベクトルを記録するなら、その作り方
        std::int64_t channelOffset = 0;            // 全テンソルのチャネルのベクトルをつないだ列での位置
        std::int64_t channelLength = 0;
    };

    // 区間 [min, max] を等分したヒストグラムを、min / max を CPU に読まずに device の上で数える
    // (torch::histc は範囲を CPU の数で受け取るので、テンソルごとに同期が要る)。
    // max == min のときは、すべて最初の区間に入れる(BN の γ の初期値 1 など)。値が NaN / Inf のときの結果は使わない
    at::Tensor deviceHistogram(const at::Tensor &flat, const at::Tensor &min, const at::Tensor &max)
    {
        const at::Tensor range = max - min;
        at::Tensor position = ((flat - min) / range * static_cast<double>(kParameterHistogramBins)).floor();
        position = position.clamp(0.0, static_cast<double>(kParameterHistogramBins - 1));
        position = torch::where(range.gt(0.0).logical_and(torch::isfinite(position)), position, torch::zeros_like(position));
        // bincount は出力の長さを決めるために最大値を CPU に読む(同期する)ので、index_add_ で数える
        return torch::zeros({kParameterHistogramBins}, flat.options()).index_add_(0, position.to(torch::kInt64), torch::ones_like(flat));
    }

    // device の上で 1 つのテンソルの値の列(Slot の順)とヒストグラムを求める。
    // initial / previous は CPU の fp32 の複製で、渡されたときだけ距離を求める(パラメータだけ。buffer は渡さない)
    void computeOnDevice(const at::Tensor &tensor, const at::Tensor *initial, const at::Tensor *previous,
                         std::vector<at::Tensor> &rows, std::vector<at::Tensor> &histograms)
    {
        const auto f64 = torch::TensorOptions().dtype(torch::kFloat64).device(tensor.device());
        const at::Tensor zero = torch::zeros({}, f64);
        std::vector<at::Tensor> slots(kSlotCount, zero);
        if (tensor.numel() == 0)
        {
            rows.push_back(torch::stack(slots));
            histograms.push_back(torch::zeros({kParameterHistogramBins}, f64));
            return;
        }
        const at::Tensor flat = tensor.detach().reshape({-1}).to(torch::kFloat64);
        slots[kSumSq] = flat.pow(2).sum();
        slots[kSum] = flat.sum();
        slots[kMin] = flat.min();
        slots[kMax] = flat.max();
        slots[kNearZero] = flat.abs().lt(1e-3).sum().to(torch::kFloat64);
        slots[kVariance] = flat.numel() > 1 ? flat.var(/*unbiased=*/false) : zero;
        if (initial != nullptr)
        {
            const at::Tensor x0 = initial->reshape({-1}).to(f64);
            slots[kInitDiffSq] = (flat - x0).pow(2).sum();
            slots[kInitSq] = x0.pow(2).sum();
            slots[kInitDot] = (flat * x0).sum();
        }
        if (previous != nullptr)
        {
            const at::Tensor prev = previous->reshape({-1}).to(f64);
            slots[kPrevDiffSq] = (flat - prev).pow(2).sum();
            slots[kPrevSq] = prev.pow(2).sum();
        }
        rows.push_back(torch::stack(slots));
        histograms.push_back(deviceHistogram(flat, slots[kMin], slots[kMax]));
    }

    // 1 次元ならそのまま、2 次元以上なら出力チャネル(0 番目の次元)ごとの L2 ノルム。0 次元・長すぎるものは記録しない
    std::optional<std::pair<ChannelReduction, at::Tensor>> channelValues(const at::Tensor &tensor)
    {
        if (tensor.dim() == 0 || tensor.numel() == 0)
        {
            return std::nullopt;
        }
        if (static_cast<std::size_t>(tensor.size(0)) > kMaxChannelVectorLength)
        {
            return std::nullopt;
        }
        if (tensor.dim() == 1)
        {
            return std::make_pair(ChannelReduction::Values, tensor.detach().to(torch::kFloat64));
        }
        const at::Tensor norms = tensor.detach().reshape({tensor.size(0), -1}).to(torch::kFloat64).pow(2).sum(1).sqrt();
        return std::make_pair(ChannelReduction::OutNorm, norms);
    }

    ParameterEpochStats summaryOf(const TensorItem &item, const double *row, const double *histogram)
    {
        ParameterEpochStats s;
        s.nodeId = item.nodeId;
        s.name = item.name;
        s.isBuffer = item.isBuffer;
        s.shape = item.shape;
        s.numel = static_cast<std::uint64_t>(item.numel);
        if (item.numel == 0)
        {
            return s;
        }
        const double n = static_cast<double>(item.numel);
        s.l2Norm = std::sqrt(row[kSumSq]);
        s.mean = row[kSum] / n;
        s.std = std::sqrt(std::max(0.0, row[kVariance]));
        s.min = row[kMin];
        s.max = row[kMax];
        s.nearZeroRatio = row[kNearZero] / n;
        if (std::isfinite(s.min) && std::isfinite(s.max))
        {
            s.histogram.reserve(kParameterHistogramBins);
            for (int b = 0; b < kParameterHistogramBins; ++b)
            {
                s.histogram.push_back(static_cast<std::uint64_t>(std::llround(histogram[b])));
            }
        }
        return s;
    }
} // namespace

ModelStatsCollector::ModelStatsCollector(std::shared_ptr<IModel> model, std::optional<std::vector<at::Tensor>> initialParameters)
    : _model(std::move(model)), _initial(std::move(initialParameters))
{
    if (!_model)
    {
        throw std::invalid_argument("ModelStatsCollector: model が null です");
    }
    _layout = _model->nodeTensorLayout();
    _nodeCount = _layout.size();

    const std::size_t paramCount = _model->parameters().size();
    _paramNode.assign(paramCount, -1);
    for (std::size_t n = 0; n < _layout.size(); ++n)
    {
        const NodeTensorLayout &node = _layout[n];
        for (std::size_t k = 0; k < node.parameterNames.size(); ++k)
        {
            _paramNode.at(node.parameterOffset + k) = static_cast<std::int64_t>(n);
        }
        if (!node.parameterNames.empty())
        {
            _paramNodes.push_back(n);
        }
    }

    if (_initial.has_value() && _initial->size() != paramCount)
    {
        // 初期の重みの数が合わない(別の構造のスナップショットなど)。比べられないので使わない
        _initial.reset();
    }

    _previous = captureParameters(*_model);
    resetEpoch();
}

std::vector<at::Tensor> ModelStatsCollector::captureParameters(const IModel &model)
{
    std::vector<at::Tensor> copies;
    for (const at::Tensor &p : model.parameters())
    {
        copies.push_back(cpuFloatCopy(p));
    }
    return copies;
}

void ModelStatsCollector::resetEpoch()
{
    _gradSum = at::Tensor();
    _gradMax = at::Tensor();
    _finiteBatches = at::Tensor();
    _nonfiniteCount = at::Tensor();
    _globalSum = at::Tensor();
    _globalMax = at::Tensor();
    _globalFinite = at::Tensor();
    _gradBatches.assign(_nodeCount, 0);
    _beforeUpdate.clear();
    _updateRatio = at::Tensor();
    _lastBatchHadGrad.assign(_nodeCount, false);
}

void ModelStatsCollector::beginEpoch()
{
    resetEpoch();
}

void ModelStatsCollector::ensureIndexTensors(const std::vector<bool> &gradMask, const at::Device &device)
{
    if (_gradIndex.defined() && _gradIndex.device() == device && gradMask == _cachedGradMask)
    {
        return;
    }
    std::vector<std::int64_t> gradIndex;
    std::vector<std::int64_t> allIndex;
    std::vector<std::uint8_t> nodeHasGrad(_nodeCount, 0);
    for (std::size_t i = 0; i < _paramNode.size(); ++i)
    {
        allIndex.push_back(_paramNode[i]);
        if (gradMask[i])
        {
            gradIndex.push_back(_paramNode[i]);
            nodeHasGrad[static_cast<std::size_t>(_paramNode[i])] = 1;
        }
    }
    const auto longOptions = torch::TensorOptions().dtype(torch::kInt64);
    _gradIndex = torch::tensor(gradIndex, longOptions).to(device);
    _allIndex = torch::tensor(allIndex, longOptions).to(device);
    _gradNodeMask = torch::tensor(std::vector<std::int64_t>(nodeHasGrad.begin(), nodeHasGrad.end()), longOptions).to(torch::kBool).to(device);
    _cachedGradMask = gradMask;
}

void ModelStatsCollector::beforeLastBatch()
{
    torch::NoGradGuard noGrad;
    _beforeUpdate.clear();
    for (const at::Tensor &p : _model->parameters())
    {
        _beforeUpdate.push_back(p.detach().clone());
    }
}

void ModelStatsCollector::afterBatch()
{
    torch::NoGradGuard noGrad;
    const std::vector<at::Tensor> params = _model->parameters();
    if (params.empty() || _nodeCount == 0)
    {
        _beforeUpdate.clear();
        return;
    }
    const at::Device device = params.front().device();

    std::vector<bool> gradMask(params.size(), false);
    std::vector<at::Tensor> grads;
    for (std::size_t i = 0; i < params.size(); ++i)
    {
        const at::Tensor &grad = params[i].grad();
        if (grad.defined() && _paramNode[i] >= 0)
        {
            gradMask[i] = true;
            grads.push_back(grad);
        }
    }
    ensureIndexTensors(gradMask, device);

    const auto f64 = torch::TensorOptions().dtype(torch::kFloat64).device(device);
    if (!_gradSum.defined())
    {
        _gradSum = torch::zeros({static_cast<std::int64_t>(_nodeCount)}, f64);
        _gradMax = torch::zeros({static_cast<std::int64_t>(_nodeCount)}, f64);
        _finiteBatches = torch::zeros({static_cast<std::int64_t>(_nodeCount)}, f64.dtype(torch::kInt64));
        _nonfiniteCount = torch::zeros({static_cast<std::int64_t>(_nodeCount)}, f64.dtype(torch::kInt64));
        _globalSum = torch::zeros({}, f64);
        _globalMax = torch::zeros({}, f64);
        _globalFinite = torch::zeros({}, f64.dtype(torch::kInt64));
    }

    std::vector<bool> nodeHadGrad(_nodeCount, false);
    for (std::size_t i = 0; i < params.size(); ++i)
    {
        if (gradMask[i])
        {
            nodeHadGrad[static_cast<std::size_t>(_paramNode[i])] = true;
        }
    }
    for (std::size_t n = 0; n < _nodeCount; ++n)
    {
        if (nodeHadGrad[n])
        {
            ++_gradBatches[n];
        }
    }

    if (!grads.empty())
    {
        // パラメータごとの ‖g‖₂ を 1 回のカーネル呼び出しで求め、ノードごとに 2 乗和を足してから平方根をとる
        const std::vector<at::Tensor> norms = at::_foreach_norm(grads);
        const at::Tensor squared = at::stack(norms).to(torch::kFloat64).pow(2);
        const at::Tensor perNode = torch::zeros({static_cast<std::int64_t>(_nodeCount)}, f64).index_add_(0, _gradIndex, squared).sqrt();

        // 勾配のなかったノードは perNode = 0(有限)なので、勾配があったノードだけを数える
        const at::Tensor finite = torch::isfinite(perNode).logical_and(_gradNodeMask);
        const at::Tensor nonfinite = torch::isfinite(perNode).logical_not().logical_and(_gradNodeMask);
        const at::Tensor finiteValues = torch::where(finite, perNode, torch::zeros_like(perNode));
        _gradSum.add_(finiteValues);
        _gradMax = torch::maximum(_gradMax, finiteValues);
        _finiteBatches.add_(finite.to(torch::kInt64));
        _nonfiniteCount.add_(nonfinite.to(torch::kInt64));

        const at::Tensor global = squared.sum().sqrt();
        const at::Tensor globalFinite = torch::isfinite(global);
        const at::Tensor globalValue = torch::where(globalFinite, global, torch::zeros_like(global));
        _globalSum.add_(globalValue);
        _globalMax = torch::maximum(_globalMax, globalValue);
        _globalFinite.add_(globalFinite.to(torch::kInt64));
    }

    if (!_beforeUpdate.empty())
    {
        // 最後のバッチの更新比 ‖θ(後) − θ(前)‖₂ / ‖θ(前)‖₂(ノードごと)
        const std::vector<at::Tensor> current(params.begin(), params.end());
        const std::vector<at::Tensor> diffs = at::_foreach_sub(current, _beforeUpdate);
        const at::Tensor diffSq = at::stack(at::_foreach_norm(diffs)).to(torch::kFloat64).pow(2);
        const at::Tensor beforeSq = at::stack(at::_foreach_norm(_beforeUpdate)).to(torch::kFloat64).pow(2);
        const at::Tensor diffNode = torch::zeros({static_cast<std::int64_t>(_nodeCount)}, f64).index_add_(0, _allIndex, diffSq).sqrt();
        const at::Tensor beforeNode = torch::zeros({static_cast<std::int64_t>(_nodeCount)}, f64).index_add_(0, _allIndex, beforeSq).sqrt();
        _updateRatio = diffNode / beforeNode;
        _lastBatchHadGrad = nodeHadGrad;
        _beforeUpdate.clear();
    }
}

ModelStatsReport ModelStatsCollector::endEpoch()
{
    torch::NoGradGuard noGrad;
    ModelStatsReport report;

    // ---- 勾配の集計を 1 回だけ CPU に読み出す ----
    std::vector<double> gradSum(_nodeCount, 0.0), gradMax(_nodeCount, 0.0), updateRatio(_nodeCount, 0.0);
    std::vector<std::int64_t> finiteBatches(_nodeCount, 0), nonfinite(_nodeCount, 0);
    const bool hasGradStats = _gradSum.defined();
    if (hasGradStats)
    {
        const at::Tensor stacked = torch::stack({_gradSum, _gradMax}).cpu();
        const at::Tensor counts = torch::stack({_finiteBatches, _nonfiniteCount}).cpu();
        for (std::size_t n = 0; n < _nodeCount; ++n)
        {
            gradSum[n] = stacked[0][static_cast<std::int64_t>(n)].item<double>();
            gradMax[n] = stacked[1][static_cast<std::int64_t>(n)].item<double>();
            finiteBatches[n] = counts[0][static_cast<std::int64_t>(n)].item<std::int64_t>();
            nonfinite[n] = counts[1][static_cast<std::int64_t>(n)].item<std::int64_t>();
        }
        const std::int64_t globalFinite = _globalFinite.item<std::int64_t>();
        if (globalFinite > 0)
        {
            report.gradNormMean = _globalSum.item<double>() / static_cast<double>(globalFinite);
            report.gradNormMax = _globalMax.item<double>();
        }
    }
    const bool hasUpdateRatio = _updateRatio.defined();
    if (hasUpdateRatio)
    {
        const at::Tensor ratio = _updateRatio.cpu();
        for (std::size_t n = 0; n < _nodeCount; ++n)
        {
            updateRatio[n] = ratio[static_cast<std::int64_t>(n)].item<double>();
        }
    }

    // ---- 重み・buffer の値を device の上で表にまとめ、CPU には表ごとに 1 回だけ読み出す ----
    // (SegNet で約 3 千万個の重みを CPU に写して計算すると、エポックごとに数百 ms かかったため)
    const std::vector<at::Tensor> params = _model->parameters();
    const std::vector<at::Tensor> modelBuffers = _model->buffers();
    std::vector<TensorItem> items;
    std::vector<at::Tensor> rows, histograms, channelParts;
    std::int64_t channelTotal = 0;
    const auto addItem = [&](const std::string &nodeId, const std::string &name, bool isBuffer, const at::Tensor &tensor,
                             const at::Tensor *initial, const at::Tensor *previous) {
        TensorItem item;
        item.nodeId = nodeId;
        item.name = name;
        item.isBuffer = isBuffer;
        item.shape = tensor.sizes().vec();
        item.numel = tensor.numel();
        computeOnDevice(tensor, initial, previous, rows, histograms);
        if (auto channel = channelValues(tensor))
        {
            item.reduction = channel->first;
            item.channelOffset = channelTotal;
            item.channelLength = channel->second.numel();
            channelTotal += item.channelLength;
            channelParts.push_back(channel->second);
        }
        items.push_back(std::move(item));
    };

    std::vector<std::int64_t> parameterRow(params.size(), -1); // パラメータ i の表の行
    for (const NodeTensorLayout &node : _layout)
    {
        for (std::size_t k = 0; k < node.parameterNames.size(); ++k)
        {
            const std::size_t i = node.parameterOffset + k;
            parameterRow[i] = static_cast<std::int64_t>(items.size());
            addItem(node.nodeId, node.parameterNames[k], false, params[i],
                    _initial.has_value() ? &(*_initial)[i] : nullptr, &_previous[i]);
        }
        for (std::size_t k = 0; k < node.bufferNames.size(); ++k)
        {
            const at::Tensor &buffer = modelBuffers.at(node.bufferOffset + k);
            if (!buffer.is_floating_point())
            {
                continue; // num_batches_tracked(整数のスカラー)は記録しない
            }
            addItem(node.nodeId, node.bufferNames[k], true, buffer, nullptr, nullptr);
        }
    }

    const at::Tensor table = rows.empty() ? at::Tensor() : torch::stack(rows).cpu().contiguous();
    const at::Tensor histogramTable = histograms.empty() ? at::Tensor() : torch::stack(histograms).cpu().contiguous();
    const at::Tensor channelTable = channelParts.empty() ? at::Tensor() : torch::cat(channelParts).to(torch::kFloat32).cpu().contiguous();
    const auto rowOf = [&](std::int64_t r) { return table.data_ptr<double>() + r * kSlotCount; };

    // ---- (A) ノードごとの値 ----
    for (const std::size_t n : _paramNodes)
    {
        const NodeTensorLayout &node = _layout[n];
        LayerEpochStats layer;
        layer.nodeId = node.nodeId;

        double weightSq = 0.0;
        double initialSq = 0.0, initialDiffSq = 0.0, initialDot = 0.0;
        double previousSq = 0.0, previousDiffSq = 0.0;
        for (std::size_t k = 0; k < node.parameterNames.size(); ++k)
        {
            const double *row = rowOf(parameterRow[node.parameterOffset + k]);
            weightSq += row[kSumSq];
            initialSq += row[kInitSq];
            initialDiffSq += row[kInitDiffSq];
            initialDot += row[kInitDot];
            previousSq += row[kPrevSq];
            previousDiffSq += row[kPrevDiffSq];
        }
        layer.weightNorm = std::sqrt(weightSq);
        if (_initial.has_value())
        {
            layer.distanceFromInit = safeRatio(std::sqrt(initialDiffSq), std::sqrt(initialSq));
            layer.cosineToInit = safeRatio(initialDot, std::sqrt(weightSq) * std::sqrt(initialSq));
        }
        layer.distanceFromPrevious = safeRatio(std::sqrt(previousDiffSq), std::sqrt(previousSq));

        if (hasGradStats && _gradBatches[n] > 0)
        {
            layer.nonfiniteBatches = static_cast<std::uint32_t>(nonfinite[n]);
            if (finiteBatches[n] > 0)
            {
                layer.gradNormMean = gradSum[n] / static_cast<double>(finiteBatches[n]);
                layer.gradNormMax = gradMax[n];
            }
        }
        if (hasUpdateRatio && _lastBatchHadGrad[n] && std::isfinite(updateRatio[n]))
        {
            layer.updateRatio = updateRatio[n];
        }
        report.layers.push_back(std::move(layer));
    }

    // ---- (B) パラメータごとの要約・(C) チャネルごとのベクトル ----
    for (std::size_t r = 0; r < items.size(); ++r)
    {
        const TensorItem &item = items[r];
        report.parameters.push_back(
            summaryOf(item, rowOf(static_cast<std::int64_t>(r)), histogramTable.data_ptr<double>() + r * kParameterHistogramBins));
        if (item.reduction.has_value())
        {
            ChannelVector v;
            v.nodeId = item.nodeId;
            v.name = item.name;
            v.isBuffer = item.isBuffer;
            v.reduction = *item.reduction;
            const float *data = channelTable.data_ptr<float>() + item.channelOffset;
            v.values.assign(data, data + item.channelLength);
            report.channels.push_back(std::move(v));
        }
    }

    // 次のエポックの「前のエポックからの距離」の基準(CPU・fp32。GPU のメモリを使わない)
    const std::vector<at::Tensor> current = captureParameters(*_model);
    _previous = current;
    resetEpoch();
    return report;
}
