#include "CheckpointComposition.hpp"

#include "checkpoint/application/impl/RemoveCheckpointUsecase.hpp"
#include "checkpoint/infrastructure/fs/RemoveCheckpoint.hpp"

#include "checkpoint/application/interface/RemoveResult.hpp"

CheckpointComposition::CheckpointComposition()
    : removeCheckpointRemover(std::make_shared<RemoveCheckpoint>())
{
}

RemoveResult CheckpointComposition::removeCheckpoint(const std::string &checkpointFilePath)
{
    RemoveCheckpointUsecase removeCheckpointUsecase(removeCheckpointRemover);
    return removeCheckpointUsecase.execute(checkpointFilePath);
}

RemoveResult CheckpointComposition::removeSnapshots(const std::string &snapshotDirPath)
{
    RemoveCheckpointUsecase removeCheckpointUsecase(removeCheckpointRemover);
    return removeCheckpointUsecase.removeDirectory(snapshotDirPath);
}
