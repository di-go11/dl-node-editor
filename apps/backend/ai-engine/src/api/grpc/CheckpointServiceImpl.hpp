#pragma once

#include "checkpoint.grpc.pb.h"

#include <string>

class CheckpointServiceImpl final : public checkpoint::v1::CheckpointService::Service
{
public:
    // checkpointOutputDir: checkpoint の保存先。学習と同じ TrainingRuntimeConfig::checkpointOutputDirPath を渡す
    explicit CheckpointServiceImpl(std::string checkpointOutputDir);

    grpc::Status RemoveCheckpoint(grpc::ServerContext *context, const checkpoint::v1::RemoveCheckpointRequest *request, checkpoint::v1::RemoveCheckpointResponse *response) override;
    grpc::Status RemoveSnapshots(grpc::ServerContext *context, const checkpoint::v1::RemoveSnapshotsRequest *request, checkpoint::v1::RemoveCheckpointResponse *response) override;

private:
    std::string _checkpointOutputDir;
};
