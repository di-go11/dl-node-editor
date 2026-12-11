#include "RemoveCheckpointUsecase.hpp"

RemoveCheckpointUsecase::RemoveCheckpointUsecase(std::shared_ptr<ICheckpointFileRemover> checkpointFileRemover)
    : _checkpointFileRemover(checkpointFileRemover)
{
}

RemoveResult RemoveCheckpointUsecase::execute(const std::string &checkpointFilePath)
{
    return _checkpointFileRemover->removeCheckpointFiles(checkpointFilePath);
}