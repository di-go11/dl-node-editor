#pragma once

#include "checkpoint/application/interface/ICheckpointFileRemover.hpp"
#include "checkpoint/application/interface/RemoveResult.hpp"
#include <string>

class RemoveCheckpoint : public ICheckpointFileRemover
{
public:
    RemoveResult removeCheckpointFiles(const std::string &checkpointFilePath) const override;
    RemoveResult removeDirectory(const std::string &directoryPath) const override;
};