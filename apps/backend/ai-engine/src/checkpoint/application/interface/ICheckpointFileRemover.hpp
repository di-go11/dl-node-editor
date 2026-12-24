#pragma once

#include "checkpoint/application/interface/RemoveResult.hpp"

#include <string>

class ICheckpointFileRemover
{
public:
    virtual ~ICheckpointFileRemover() = default;

    virtual RemoveResult removeCheckpointFiles(const std::string &checkpointFilePath) const = 0;

    // ディレクトリを中身ごと消す(重みのスナップショットの置き場)。なければ何もせず成功にする
    virtual RemoveResult removeDirectory(const std::string &directoryPath) const = 0;
};