#pragma once

class CheckpointServiceImpl final : public checkpoint::v1::Checkpoint::Service
{
public:
    grpc::Status DeleteCheckpoint(grpc::ServerContext *context, const checkpoint::v1::DeleteCheckpointRequest *request, checkpoint::v1::DeleteCheckpointResponse *response) override;
};