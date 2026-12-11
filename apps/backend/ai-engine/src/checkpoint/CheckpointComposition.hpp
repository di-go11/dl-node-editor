#pragma once

#include "checkpoint/application/interface/ICheckpointFileRemover.hpp"
#include <memory>
#include <string>

struct RemoveResult;

class CheckpointComposition
{
public:
    CheckpointComposition();
    RemoveResult removeCheckpoint(const std::string &checkpointFilePath);

private:
    std::shared_ptr<ICheckpointFileRemover> removeCheckpointRemover;
};