#include "checkpoint/infrastructure/torch/SnapshotStore.hpp"

#include "checkpoint/infrastructure/fs/CheckpointLocation.hpp"
#include "checkpoint/infrastructure/torch/ModelGraphArchive.hpp"
#include "training/adapters/interfaces/IModel.hpp"
#include "training/entities/domain_objects/model_graph/ModelGraphFingerprint.hpp"

#include <torch/torch.h>

#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <system_error>
#include <utility>

namespace checkpoint::infrastructure::libtorch
{
    namespace
    {
        // 保存する形に直す。浮動小数点は指定の精度にし、整数(num_batches_tracked)はそのまま。CPU に置く
        at::Tensor toStored(const at::Tensor &t, SnapshotPrecision precision)
        {
            at::Tensor cpu = t.detach().to(torch::kCPU);
            if (cpu.is_floating_point())
            {
                cpu = cpu.to(precision == SnapshotPrecision::FP16 ? torch::kFloat16 : torch::kFloat32);
            }
            return cpu.contiguous();
        }

        std::uint64_t storedBytes(const std::vector<at::Tensor> &tensors, SnapshotPrecision precision)
        {
            std::uint64_t bytes = 0;
            for (const at::Tensor &t : tensors)
            {
                const std::uint64_t elementSize = t.is_floating_point()
                                                      ? (precision == SnapshotPrecision::FP16 ? 2u : 4u)
                                                      : static_cast<std::uint64_t>(t.element_size());
                bytes += static_cast<std::uint64_t>(t.numel()) * elementSize;
            }
            return bytes;
        }
    } // namespace

    SnapshotStore::SnapshotStore(std::shared_ptr<IModel> model, std::string outputDir, std::string modelId, ModelGraph modelGraph,
                                 std::uint64_t minFreeBytes)
        : _model(std::move(model)),
          _outputDir(std::move(outputDir)),
          _modelId(std::move(modelId)),
          _modelGraph(std::move(modelGraph)),
          _minFreeBytes(minFreeBytes)
    {
        if (_modelId.empty())
        {
            throw std::invalid_argument("SnapshotStore: modelId が空です");
        }
    }

    std::optional<std::uint64_t> SnapshotStore::save(unsigned int epoch, SnapshotPrecision precision)
    {
        return write(epoch, _model->parameters(), _model->buffers(), precision);
    }

    void SnapshotStore::hold(unsigned int epoch)
    {
        // GPU のメモリを使わないよう、CPU に複製する(モデルと記憶域を共有しない)
        Held held;
        held.epoch = epoch;
        for (const at::Tensor &p : _model->parameters())
        {
            held.params.push_back(p.detach().to(torch::kCPU, /*non_blocking=*/false, /*copy=*/true));
        }
        for (const at::Tensor &b : _model->buffers())
        {
            held.buffers.push_back(b.detach().to(torch::kCPU, /*non_blocking=*/false, /*copy=*/true));
        }
        _held = std::move(held);
    }

    std::optional<std::uint64_t> SnapshotStore::saveHeld(SnapshotPrecision precision)
    {
        if (!_held.has_value())
        {
            return std::nullopt;
        }
        return write(_held->epoch, _held->params, _held->buffers, precision);
    }

    void SnapshotStore::releaseHeld()
    {
        _held.reset();
    }

    std::optional<std::uint64_t> SnapshotStore::write(unsigned int epoch, const std::vector<at::Tensor> &params,
                                                      const std::vector<at::Tensor> &buffers, SnapshotPrecision precision) const
    {
        const std::filesystem::path path = snapshotFilePath(_outputDir, _modelId, epoch);
        std::filesystem::create_directories(path.parent_path());

        // ディスクの空きの確認。書いた後に minFreeBytes が残らないなら書かない(学習は止めない)
        const std::uint64_t estimate = storedBytes(params, precision) + storedBytes(buffers, precision);
        std::error_code ec;
        const std::filesystem::space_info space = std::filesystem::space(path.parent_path(), ec);
        if (!ec && space.available < estimate + _minFreeBytes)
        {
            std::cerr << "  -> snapshot skipped (epoch " << epoch << "): ディスクの空きが足りません (空き "
                      << space.available / (1024 * 1024) << " MiB, 必要 " << (estimate + _minFreeBytes) / (1024 * 1024)
                      << " MiB)" << std::endl;
            return std::nullopt;
        }

        torch::serialize::OutputArchive modelArchive;
        modelArchive.write("model_param_count", torch::tensor(static_cast<int64_t>(params.size())));
        for (std::size_t i = 0; i < params.size(); ++i)
        {
            modelArchive.write("model_param_" + std::to_string(i), toStored(params[i], precision));
        }
        modelArchive.write("model_buffer_count", torch::tensor(static_cast<int64_t>(buffers.size())));
        for (std::size_t i = 0; i < buffers.size(); ++i)
        {
            modelArchive.write("model_buffer_" + std::to_string(i), toStored(buffers[i], precision));
        }

        torch::serialize::OutputArchive archive;
        archive.write("model", modelArchive);
        torch::serialize::OutputArchive graphArchive;
        writeModelGraph(graphArchive, _modelGraph);
        archive.write("model_graph", graphArchive);
        archive.write("model_graph_fingerprint", c10::IValue(modelGraphFingerprint(_modelGraph)));
        archive.write("epoch", torch::tensor(static_cast<int64_t>(epoch)));
        archive.write("precision", c10::IValue(std::string(precision == SnapshotPrecision::FP16 ? "fp16" : "fp32")));

        // 一時ファイルに書いてから置き換える(途中で落ちても、壊れたファイルが残らないように)
        const std::filesystem::path tmp = path.string() + ".tmp";
        archive.save_to(tmp.string());
        std::filesystem::rename(tmp, path);
        return static_cast<std::uint64_t>(std::filesystem::file_size(path));
    }

    std::optional<std::vector<at::Tensor>> readSnapshotParameters(const std::string &path)
    {
        if (!std::filesystem::exists(path))
        {
            return std::nullopt;
        }
        try
        {
            torch::serialize::InputArchive archive;
            archive.load_from(path);
            torch::serialize::InputArchive modelArchive;
            archive.read("model", modelArchive);
            at::Tensor countTensor;
            modelArchive.read("model_param_count", countTensor);
            const auto count = static_cast<std::size_t>(countTensor.item<int64_t>());
            std::vector<at::Tensor> params;
            params.reserve(count);
            for (std::size_t i = 0; i < count; ++i)
            {
                at::Tensor p;
                modelArchive.read("model_param_" + std::to_string(i), p);
                params.push_back(p.to(torch::kCPU, torch::kFloat32));
            }
            return params;
        }
        catch (const std::exception &e)
        {
            std::cerr << "[warn] スナップショットを読めません: " << path << " (" << e.what() << ")" << std::endl;
            return std::nullopt;
        }
    }
}
