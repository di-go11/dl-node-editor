#pragma once

#include "../interface/ICheckpointFileRemover.hpp"

#include <memory>
#include <string>

class RemoveCheckpointUsecase
{
public:
    explicit RemoveCheckpointUsecase(std::shared_ptr<ICheckpointFileRemover> checkpointFileRemover);
    RemoveResult execute(const std::string &checkpointFilePath);
    RemoveResult removeDirectory(const std::string &directoryPath);

private:
    std::shared_ptr<ICheckpointFileRemover> _checkpointFileRemover;
};
