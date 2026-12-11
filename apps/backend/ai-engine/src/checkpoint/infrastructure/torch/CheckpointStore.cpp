#include "checkpoint/infrastructure/torch/CheckpointStore.hpp"
#include "training/adapters/interfaces/IModel.hpp"
#include "training/adapters/interfaces/IOptimizer.hpp"
#include "checkpoint/infrastructure/torch/CheckpointArchiveIO.hpp"
#include <torch/torch.h>
#include <filesystem>
#include <stdexcept>
#include <utility>

namespace checkpoint::infrastructure::libtorch
{
    CheckpointStore::CheckpointStore(std::shared_ptr<IModel> model,
                                     std::shared_ptr<IOptimizer> optimizer,
                                     std::string outputDir,
                                     std::string modelId,
                                     ModelGraph modelGraph)
        : _model(std::move(model)),
          _optimizer(std::move(optimizer)),
          _outputDir(std::move(outputDir)),
          _modelId(std::move(modelId)),
          _modelGraph(std::move(modelGraph))
    {
        // 空のまま既定名にすると、別モデルの学習どうしが同じファイルを上書き・再開してしまうため拒否する。
        if (_modelId.empty())
        {
            throw std::invalid_argument("CheckpointStore: modelId が空です");
        }
    }

    std::string CheckpointStore::checkpointPath(CheckpointKind kind) const
    {
        return checkpointFilePath(_outputDir, _modelId, kind);
    }

    void CheckpointStore::writeCheckpoint(const std::string &path, const CheckpointMeta &meta)
    {
        std::filesystem::create_directories(std::filesystem::path(path).parent_path());

        torch::serialize::OutputArchive archive;
        writeCheckpointArchive(archive, *_model, *_optimizer, _modelGraph, meta);
        archive.save_to(path);
    }

    void CheckpointStore::saveBest(const CheckpointMeta &meta) { writeCheckpoint(checkpointPath(CheckpointKind::Best), meta); }
    void CheckpointStore::saveLast(const CheckpointMeta &meta) { writeCheckpoint(checkpointPath(CheckpointKind::Last), meta); }

    CheckpointMeta CheckpointStore::loadBest()
    {
        return loadFrom(checkpointPath(CheckpointKind::Best));
    }

    CheckpointMeta CheckpointStore::loadLast()
    {
        return loadFrom(checkpointPath(CheckpointKind::Last));
    }

    CheckpointMeta CheckpointStore::loadFrom(const std::string &checkpointPath)
    {
        if (!std::filesystem::exists(checkpointPath))
        {
            throw std::runtime_error("CheckpointStore::loadFrom: checkpoint not found: " + checkpointPath);
        }

        torch::serialize::InputArchive archive;
        archive.load_from(checkpointPath);

        // 注入済みの _model / _optimizer へ in-place 復元する(構造は変えない)。
        // checkpoint から構造ごと作り直す経路は CheckpointModelLoader が担当。
        return readCheckpointArchive(archive, *_model, *_optimizer, _modelGraph);
    }
}
