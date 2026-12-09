#pragma once

#include "checkpoint/application/interface/ICheckpointFileRemover.hpp"
#include <string>

class DeleteCheckpointRemover : public ICheckpointFileRemover
{
public:
    bool removeCheckpointFiles(const std::string &checkpointFilePath) const override;
};