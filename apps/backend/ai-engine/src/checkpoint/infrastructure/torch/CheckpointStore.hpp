#pragma once

#include "checkpoint/infrastructure/fs/CheckpointLocation.hpp"
#include "training/application/interfaces/ICheckpointStore.hpp"
#include "training/entities/domain_objects/model_graph/ModelGraph.hpp"

#include <memory>
#include <string>

class IModel;
class IOptimizer;

// libtorch(torch::serialize の archive)で checkpoint を読み書きする実装をまとめる。
// namespace を torch にしないのは、中で書く torch::serialize::... が自分の namespace を指してしまうため。
namespace checkpoint::infrastructure::libtorch
{
    class CheckpointStore : public ICheckpointStore
    {
    public:
        // modelId はファイル名(<modelId>_best.pt / _last.pt)に使う。空なら std::invalid_argument。
        // ファイルの置き場の規則は checkpoint/infrastructure/fs/CheckpointLocation に従う。
        CheckpointStore(std::shared_ptr<IModel> model, std::shared_ptr<IOptimizer> optimizer, std::string outputDir, std::string modelId, ModelGraph modelGraph);

        void saveBest(const CheckpointMeta &meta) override;
        void saveLast(const CheckpointMeta &meta) override;
        CheckpointMeta loadBest() override;
        CheckpointMeta loadLast() override;
        CheckpointMeta loadFrom(const std::string &checkpointPath) override;

    private:
        std::shared_ptr<IModel> _model;
        std::shared_ptr<IOptimizer> _optimizer;
        std::string _outputDir;
        std::string _modelId;
        ModelGraph _modelGraph; // モデル構造の指紋を保持する。チェックポイントの復元時に、モデル構造が一致するかを確認するために使用する。
        std::string checkpointPath(CheckpointKind kind) const;
        void writeCheckpoint(const std::string &path, const CheckpointMeta &meta);
    };
}
