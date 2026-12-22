#include "training/infrastructure/torch_model/stats/ModelStatsCollector.hpp"

#include "training/adapters/interfaces/IModel.hpp"

#include <torch/torch.h>

#include <cmath>
#include <stdexcept>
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

    double squaredNorm(const at::Tensor &t)
    {
        return t.pow(2).sum(torch::kFloat64).item<double>();
    }

    ParameterEpochStats summarize(const std::string &nodeId, const std::string &name, bool isBuffer, const at::Tensor &cpu)
    {
        ParameterEpochStats s;
        s.nodeId = nodeId;
        s.name = name;
        s.isBuffer = isBuffer;
        s.shape = cpu.sizes().vec();
        s.numel = static_cast<std::uint64_t>(cpu.numel());
        if (cpu.numel() == 0)
        {
            return s;
        }
        const at::Tensor flat = cpu.reshape({-1}).to(torch::kFloat64);
        s.l2Norm = std::sqrt(flat.pow(2).sum().item<double>());
        s.mean = flat.mean().item<double>();
        s.std = flat.numel() > 1 ? flat.std(/*unbiased=*/false).item<double>() : 0.0;
        s.min = flat.min().item<double>();
        s.max = flat.max().item<double>();
        s.nearZeroRatio = flat.abs().lt(1e-3).sum().item<double>() / static_cast<double>(flat.numel());

        if (std::isfinite(s.min) && std::isfinite(s.max))
        {
            if (s.min == s.max)
            {
                // すべて同じ値(BN の γ の初期値 1 など)。histc は min == max を「データの範囲を使う」と解釈するので、自分で数える
                s.histogram.assign(kParameterHistogramBins, 0);
                s.histogram[0] = s.numel;
            }
            else
            {
                const at::Tensor counts = torch::histc(flat, kParameterHistogramBins, s.min, s.max);
                const at::Tensor counts64 = counts.to(torch::kInt64).contiguous();
                const std::int64_t *data = counts64.data_ptr<std::int64_t>();
                s.histogram.assign(data, data + counts64.numel());
            }
        }
        return s;
    }

    // 1 次元ならそのまま、2 次元以上なら出力チャネル(0 番目の次元)ごとの L2 ノルム。0 次元・長すぎるものは nullopt
    std::optional<ChannelVector> channelVector(const std::string &nodeId, const std::string &name, bool isBuffer, const at::Tensor &cpu)
    {
        if (cpu.dim() == 0 || cpu.numel() == 0)
        {
            return std::nullopt;
        }
        ChannelVector v;
        v.nodeId = nodeId;
        v.name = name;
        v.isBuffer = isBuffer;
        at::Tensor values;
        if (cpu.dim() == 1)
        {
            v.reduction = ChannelReduction::Values;
            values = cpu;
        }
        else
        {
            v.reduction = ChannelReduction::OutNorm;
            values = cpu.reshape({cpu.size(0), -1}).to(torch::kFloat64).pow(2).sum(1).sqrt();
        }
        if (static_cast<std::size_t>(values.numel()) > kMaxChannelVectorLength)
        {
            return std::nullopt;
        }
        const at::Tensor contiguous = values.to(torch::kFloat32).contiguous();
        const float *data = contiguous.data_ptr<float>();
        v.values.assign(data, data + contiguous.numel());
        return v;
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

    // ---- 重みを 1 回 CPU に写し、距離・統計量を CPU で計算する ----
    const std::vector<at::Tensor> current = captureParameters(*_model);
    std::vector<at::Tensor> buffers;
    for (const at::Tensor &b : _model->buffers())
    {
        buffers.push_back(b.detach().to(torch::kCPU));
    }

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
            const std::size_t i = node.parameterOffset + k;
            const at::Tensor &p = current[i];
            weightSq += squaredNorm(p);
            if (_initial.has_value())
            {
                const at::Tensor &p0 = (*_initial)[i];
                initialSq += squaredNorm(p0);
                initialDiffSq += squaredNorm(p - p0);
                initialDot += (p.to(torch::kFloat64) * p0.to(torch::kFloat64)).sum().item<double>();
            }
            const at::Tensor &prev = _previous[i];
            previousSq += squaredNorm(prev);
            previousDiffSq += squaredNorm(p - prev);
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
    for (const NodeTensorLayout &node : _layout)
    {
        for (std::size_t k = 0; k < node.parameterNames.size(); ++k)
        {
            const at::Tensor &p = current[node.parameterOffset + k];
            report.parameters.push_back(summarize(node.nodeId, node.parameterNames[k], false, p));
            if (auto v = channelVector(node.nodeId, node.parameterNames[k], false, p))
            {
                report.channels.push_back(std::move(*v));
            }
        }
        for (std::size_t k = 0; k < node.bufferNames.size(); ++k)
        {
            const at::Tensor &b = buffers.at(node.bufferOffset + k);
            if (!b.is_floating_point())
            {
                continue; // num_batches_tracked(整数のスカラー)は記録しない
            }
            const at::Tensor bf = b.to(torch::kFloat32);
            report.parameters.push_back(summarize(node.nodeId, node.bufferNames[k], true, bf));
            if (auto v = channelVector(node.nodeId, node.bufferNames[k], true, bf))
            {
                report.channels.push_back(std::move(*v));
            }
        }
    }

    _previous = current;
    resetEpoch();
    return report;
}
