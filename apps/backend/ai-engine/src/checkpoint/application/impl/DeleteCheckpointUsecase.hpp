#pragma once

#include "../interface/ICheckpointFileRemover.hpp"

#include <memory>
#include <string>

class DeleteCheckpointUsecase
{
public:
    DeleteCheckpointUsecase(std::shared_ptr<ICheckpointFileRemover> checkpointFileRemover);

private:
    std::shared_ptr<ICheckpointFileRemover> checkpointFileRemover;
    std::string checkpointFilePath;
};
