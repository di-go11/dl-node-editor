#include "training/infrastructure/analysis/WeightSpace.hpp"

#include "training/adapters/interfaces/ILoss.hpp"
#include "training/adapters/interfaces/IModel.hpp"

#include <torch/torch.h>

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace training::infrastructure::analysis
{
    PrincipalDirections principalDirections(const std::vector<std::vector<at::Tensor>> &snapshots, std::size_t centerIndex,
                                            int maxDims)
    {
        PrincipalDirections result;
        const std::size_t count = snapshots.size();
        if (count < 2 || centerIndex >= count || maxDims <= 0)
        {
            result.coordinates.assign(count, {});
            return result;
        }
        const std::size_t tensorCount = snapshots[centerIndex].size();

        // ずれ D_k = θ_k − θ_c(k ≠ c)。グラム行列 G = D Dᵀ をテンソルごとに足す
        std::vector<std::size_t> others;
        for (std::size_t k = 0; k < count; ++k)
        {
            if (k != centerIndex)
            {
                others.push_back(k);
            }
        }
        const auto m = static_cast<std::int64_t>(others.size());
        const auto f64 = torch::TensorOptions().dtype(torch::kFloat64);
        at::Tensor gram = torch::zeros({m, m}, f64);
        const auto differencesOf = [&](std::size_t t) {
            std::vector<at::Tensor> rows;
            const at::Tensor center = snapshots[centerIndex][t].reshape({-1}).to(torch::kFloat64);
            for (const std::size_t k : others)
            {
                rows.push_back(snapshots[k][t].reshape({-1}).to(torch::kFloat64) - center);
            }
            return torch::stack(rows); // [m, n_t]
        };
        for (std::size_t t = 0; t < tensorCount; ++t)
        {
            const at::Tensor d = differencesOf(t);
            gram += d.mm(d.t());
        }

        // 固有値の大きい順(eigh は小さい順に返す)
        const auto [eigenvalues, eigenvectors] = torch::linalg_eigh(gram);
        const double total = eigenvalues.clamp_min(0.0).sum().item<double>();
        const double tolerance = std::max(total, 1e-300) * 1e-12;
        std::vector<std::int64_t> picked;
        for (std::int64_t i = m - 1; i >= 0 && static_cast<int>(picked.size()) < maxDims; --i)
        {
            if (eigenvalues[i].item<double>() > tolerance)
            {
                picked.push_back(i);
            }
        }

        result.coordinates.assign(count, std::vector<double>(picked.size(), 0.0));
        for (std::size_t p = 0; p < picked.size(); ++p)
        {
            const double lambda = eigenvalues[picked[p]].item<double>();
            const double sigma = std::sqrt(lambda);
            const at::Tensor v = eigenvectors.select(1, picked[p]); // [m]
            result.explainedVarianceRatio.push_back(total > 0.0 ? lambda / total : 0.0);
            // 座標: (θ_k − θ_c)・u_p = σ_p v_p[k]
            for (std::int64_t j = 0; j < m; ++j)
            {
                result.coordinates[others[static_cast<std::size_t>(j)]][p] = sigma * v[j].item<double>();
            }
            // 方向: u_p = Dᵀ v_p / σ_p(テンソルごと)
            std::vector<at::Tensor> direction;
            const at::Tensor weights = v / sigma;
            for (std::size_t t = 0; t < tensorCount; ++t)
            {
                const at::Tensor d = differencesOf(t);
                direction.push_back(weights.unsqueeze(0).mm(d).reshape(snapshots[centerIndex][t].sizes()).to(torch::kFloat32));
            }
            result.directions.push_back(std::move(direction));
        }
        return result;
    }

    std::vector<at::Tensor> filterNormalizedDirection(const std::vector<at::Tensor> &center, std::uint64_t seed,
                                                      bool includeVectors)
    {
        auto generator = at::make_generator<at::CPUGeneratorImpl>(seed);
        std::vector<at::Tensor> direction;
        for (const at::Tensor &weight : center)
        {
            const at::Tensor w = weight.to(torch::kCPU, torch::kFloat32);
            at::Tensor d = at::randn(w.sizes(), generator, torch::TensorOptions().dtype(torch::kFloat32));
            if (w.dim() <= 1)
            {
                direction.push_back(includeVectors ? d * (w.norm() / d.norm().clamp_min(1e-12)) : torch::zeros_like(w));
                continue;
            }
            const at::Tensor wNorm = w.reshape({w.size(0), -1}).norm(2, 1);
            const at::Tensor dNorm = d.reshape({d.size(0), -1}).norm(2, 1).clamp_min(1e-12);
            std::vector<std::int64_t> shape(static_cast<std::size_t>(w.dim()), 1);
            shape[0] = w.size(0);
            d = d * (wNorm / dNorm).reshape(shape);
            direction.push_back(d);
        }
        return direction;
    }

    void evaluateLandscape(IModel &model, ILoss &loss, const std::vector<LandscapeBatch> &batches,
                           const std::vector<std::size_t> &indices, const std::vector<at::Tensor> &d1,
                           const std::vector<at::Tensor> &d2, LossLandscape &landscape)
    {
        if (batches.empty())
        {
            throw std::invalid_argument("evaluateLandscape: 評価に使うバッチがありません");
        }
        if (d1.size() != indices.size() || d2.size() != indices.size())
        {
            throw std::invalid_argument("evaluateLandscape: 方向のテンソルの数が対象のパラメータの数と合いません");
        }
        const std::vector<at::Tensor> params = model.parameters();

        // 対象でないパラメータは勾配を求めない(計算を減らす)。終わったら元に戻す
        std::vector<bool> requiresGrad;
        std::vector<bool> selected(params.size(), false);
        for (const std::size_t i : indices)
        {
            selected.at(i) = true;
        }
        for (std::size_t i = 0; i < params.size(); ++i)
        {
            requiresGrad.push_back(params[i].requires_grad());
            params[i].requires_grad_(selected[i]);
        }

        std::vector<at::Tensor> target, center, dir1, dir2;
        for (std::size_t j = 0; j < indices.size(); ++j)
        {
            const at::Tensor &p = params[indices[j]];
            target.push_back(p);
            center.push_back(p.detach().clone());
            dir1.push_back(d1[j].to(p.device(), p.scalar_type()));
            dir2.push_back(d2[j].to(p.device(), p.scalar_type()));
        }

        model.setEval();
        const double batchWeight = 1.0 / static_cast<double>(batches.size());
        std::vector<at::Tensor> lossValues, gradX, gradY;
        for (const double y : landscape.ys)
        {
            for (const double x : landscape.xs)
            {
                {
                    torch::NoGradGuard noGrad;
                    for (std::size_t j = 0; j < target.size(); ++j)
                    {
                        target[j].copy_(center[j] + dir1[j] * x + dir2[j] * y);
                    }
                }
                for (at::Tensor &p : target)
                {
                    p.mutable_grad() = at::Tensor();
                }
                at::Tensor total;
                for (const LandscapeBatch &batch : batches)
                {
                    at::Tensor prediction = model.forward(batch.input);
                    at::Tensor value;
                    loss.lossOut(prediction, batch.target, value);
                    (value * batchWeight).backward();
                    const at::Tensor contribution = value.detach().to(torch::kFloat64) * batchWeight;
                    total = total.defined() ? total + contribution : contribution;
                }
                at::Tensor gx = torch::zeros({}, total.options());
                at::Tensor gy = torch::zeros({}, total.options());
                for (std::size_t j = 0; j < target.size(); ++j)
                {
                    const at::Tensor &grad = target[j].grad();
                    if (!grad.defined())
                    {
                        continue;
                    }
                    gx = gx - (grad.to(torch::kFloat64) * dir1[j].to(torch::kFloat64)).sum();
                    gy = gy - (grad.to(torch::kFloat64) * dir2[j].to(torch::kFloat64)).sum();
                }
                lossValues.push_back(total);
                gradX.push_back(gx);
                gradY.push_back(gy);
            }
        }

        // 元に戻す
        {
            torch::NoGradGuard noGrad;
            for (std::size_t j = 0; j < target.size(); ++j)
            {
                target[j].copy_(center[j]);
                target[j].mutable_grad() = at::Tensor();
            }
        }
        for (std::size_t i = 0; i < params.size(); ++i)
        {
            params[i].requires_grad_(requiresGrad[i]);
        }

        // CPU に読み出すのは最後に 1 回だけ(格子の点ごとに同期しない)
        const auto toVector = [](const std::vector<at::Tensor> &values) {
            const at::Tensor cpu = torch::stack(values).to(torch::kCPU, torch::kFloat64).contiguous();
            const double *data = cpu.data_ptr<double>();
            return std::vector<double>(data, data + cpu.numel());
        };
        landscape.losses = toVector(lossValues);
        landscape.gradX = toVector(gradX);
        landscape.gradY = toVector(gradY);
    }
}
