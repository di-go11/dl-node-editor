#pragma once

#include <string>

class ICheckpointFileRemover
{
public:
    virtual ~ICheckpointFileRemover() = default;

    virtual bool removeCheckpointFiles(const std::string &checkpointFilePath) const = 0;
};