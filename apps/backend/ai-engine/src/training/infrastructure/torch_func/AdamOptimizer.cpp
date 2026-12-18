#include "training/infrastructure/torch_func/AdamOptimizer.hpp"
#include "training/infrastructure/torch_func/OptimizerLoadKeepingOptions.hpp"
#include "training/infrastructure/torch_func/OptimizerStateDeviceSync.hpp"
#include "training/infrastructure/torch_model/TorchCheckpointArchive.hpp"

#include <torch/torch.h>

AdamOptimizer::AdamOptimizer(std::vector<at::Tensor> &parameters, double learningRate, double beta1, double beta2, double eps, double weight_decay)
{
    _optim = std::make_unique<torch::optim::Adam>(parameters, torch::optim::AdamOptions(learningRate).betas(std::make_pair(beta1, beta2)).eps(eps).weight_decay(weight_decay));
}

// ここは <torch/torch.h> を include 済みで torch::optim::Adam が完全型のため、
// unique_ptr の破棄コードをこの TU に閉じ込められる。
AdamOptimizer::~AdamOptimizer() = default;

void AdamOptimizer::resetGradients()
{
    _optim->zero_grad();
}

void AdamOptimizer::updateParmeters()
{
    _optim->step();
}

void AdamOptimizer::writeTo(ICheckpointWriter &archive) const
{
    _optim->save(toTorchArchive(archive));
}

void AdamOptimizer::updateLearningRate(double learningRate)
{
    for (auto &group : _optim->param_groups())
    {
        group.options().set_lr(learningRate);
    }
}

void AdamOptimizer::readFrom(ICheckpointReader &archive)
{
    // 状態(exp_avg / exp_avg_sq / step)は checkpoint から引き継ぎ、lr などは今回の指定値のまま残す
    // (学習再開時にハイパーパラメータを変えられるようにするため)。
    training::infrastructure::torch_func::loadStateKeepingOptions<torch::optim::AdamOptions>(
        *_optim, toTorchArchive(archive));

    // load 直後は state が保存時の device 上にあるため、param の device へ揃える
    // (CPU 保存 → GPU 再開 などで step() が壊れるのを防ぐ)。
    training::infrastructure::torch_func::syncOptimizerStateToParamDevice<torch::optim::AdamParamState>(
        *_optim,
        [](torch::optim::AdamParamState &s, const torch::Device &dev)
        {
            if (s.exp_avg().defined())
                s.exp_avg(s.exp_avg().to(dev));
            if (s.exp_avg_sq().defined())
                s.exp_avg_sq(s.exp_avg_sq().to(dev));
            if (s.max_exp_avg_sq().defined())
                s.max_exp_avg_sq(s.max_exp_avg_sq().to(dev));
        });
}

double AdamOptimizer::learningRate() const
{
    // updateLearningRate は全 param group に同じ値を入れるので、先頭の group を読めば足りる
    return _optim->param_groups().at(0).options().get_lr();
}
