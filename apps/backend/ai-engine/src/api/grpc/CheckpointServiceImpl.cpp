#include "CheckpointServiceImpl.hpp"

#include "checkpoint/CheckpointComposition.hpp"
#include "checkpoint/application/interface/RemoveResult.hpp"
#include "checkpoint/entities/ModelId.hpp"
#include "checkpoint/infrastructure/fs/CheckpointLocation.hpp"

#include <utility>
#include <vector>

namespace
{
    void toProtoRemoveCheckpointResponse(const RemoveResult &result, checkpoint::v1::RemoveCheckpointResponse *response)
    {
        response->set_success(result.success);
        response->set_message(result.message);
    }
}

CheckpointServiceImpl::CheckpointServiceImpl(std::string checkpointOutputDir)
    : _checkpointOutputDir(std::move(checkpointOutputDir))
{
}

// model_id の checkpoint ファイル(_best.pt / _last.pt)をすべて消す。
// ファイルが1つもなくても成功にする(削除は冪等。途中で失敗しても、もう一度呼べば最後まで消える)。
// 削除の失敗は RPC としては OK で返し、応答の success = false と message で伝える。
grpc::Status CheckpointServiceImpl::RemoveCheckpoint(grpc::ServerContext * /*context*/,
                                                     const checkpoint::v1::RemoveCheckpointRequest *request,
                                                     checkpoint::v1::RemoveCheckpointResponse *response)
{
    const std::string &modelId = request->model_id();
    if (!isValidModelId(modelId))
    {
        return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT,
                            "model_id is empty or contains characters other than alphanumerics, '-' and '_': " + modelId);
    }

    CheckpointComposition checkpointComposition;
    const std::vector<std::string> checkpointFiles = listCheckpointFiles(_checkpointOutputDir, modelId);

    for (const std::string &checkpointFile : checkpointFiles)
    {
        const RemoveResult result = checkpointComposition.removeCheckpoint(checkpointFile);
        if (!result.success)
        {
            // 最初に失敗したファイルで止める
            toProtoRemoveCheckpointResponse(result, response);
            return grpc::Status::OK;
        }
    }

    toProtoRemoveCheckpointResponse(RemoveResult{true, ""}, response);
    return grpc::Status::OK;
}
