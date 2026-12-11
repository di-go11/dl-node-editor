#pragma once

#include "checkpoint/application/interface/RemoveResult.hpp"

#include <string>

class ICheckpointFileRemover
{
public:
    virtual ~ICheckpointFileRemover() = default;

    virtual RemoveResult removeCheckpointFiles(const std::string &checkpointFilePath) const = 0;
};