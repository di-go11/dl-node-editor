#include "CheckpointServiceImpl.hpp"
#include "checkpoint/application/impl/DeleteCheckpointUsecase.hpp"

grpc::Status CheckpointServiceImpl::DeleteCheckpoint(grpc::ServerContext *context, const checkpoint::v1::DeleteCheckpointRequest *request, checkpoint::v1::DeleteCheckpointResponse *response)
{
    try
    {
    }
}