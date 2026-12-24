#pragma once

#include "training/application/interfaces/ISnapshotStore.hpp"
#include "training/entities/domain_objects/model_graph/ModelGraph.hpp"

#include <ATen/Tensor.h>

#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

class IModel;

namespace checkpoint::infrastructure::libtorch
{
    // 重みのスナップショットを <outputDir>/snapshots/<modelId>/e<epoch>.pt に書く。
    //
    // ファイルのレイアウト(checkpoint の model と同じ書き方なので、TorchModel::readFrom でそのまま読める):
    //   model                   : model_param_count / model_param_<i> / model_buffer_count / model_buffer_<i>
    //                             (FP16 なら浮動小数点のテンソルを fp16 にして書く。読むときに fp32 に戻る)
    //   model_graph             : ModelGraph 本体
    //   model_graph_fingerprint : string
    //   epoch                   : int64(終了したエポック数。初期の重みは 0)
    //   precision               : string(fp32 / fp16)
    // optimizer の状態は入れない。
    class SnapshotStore : public ISnapshotStore
    {
    public:
        // minFreeBytes: 書いた後にこれだけの空きが残らないなら書かない(既定 5 GiB)
        SnapshotStore(std::shared_ptr<IModel> model, std::string outputDir, std::string modelId, ModelGraph modelGraph,
                      std::uint64_t minFreeBytes = kDefaultMinFreeBytes);

        std::optional<std::uint64_t> save(unsigned int epoch, SnapshotPrecision precision) override;
        void hold(unsigned int epoch) override;
        std::optional<std::uint64_t> saveHeld(SnapshotPrecision precision) override;
        void releaseHeld() override;

        static constexpr std::uint64_t kDefaultMinFreeBytes = 5ull * 1024ull * 1024ull * 1024ull;

    private:
        std::shared_ptr<IModel> _model;
        std::string _outputDir;
        std::string _modelId;
        ModelGraph _modelGraph;
        std::uint64_t _minFreeBytes;

        // hold した重み(CPU・元の型の複製)
        struct Held
        {
            unsigned int epoch = 0;
            std::vector<at::Tensor> params;
            std::vector<at::Tensor> buffers;
        };
        std::optional<Held> _held;

        std::optional<std::uint64_t> write(unsigned int epoch, const std::vector<at::Tensor> &params,
                                           const std::vector<at::Tensor> &buffers, SnapshotPrecision precision) const;
    };

    // スナップショットのパラメータを、CPU・fp32 のテンソルとして読む(model.parameters() と同じ並び)。
    // ファイルがない・読めないときは nullopt。再開のときに、初期の重み(e00000.pt)を層ごとの統計の基準にするために使う。
    std::optional<std::vector<at::Tensor>> readSnapshotParameters(const std::string &path);
}
