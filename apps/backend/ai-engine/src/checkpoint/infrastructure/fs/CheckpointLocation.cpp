#include "checkpoint/infrastructure/fs/CheckpointLocation.hpp"

#include <cstdio>
#include <filesystem>
#include <stdexcept>

std::string checkpointFilePath(const std::string &outputDir, const std::string &modelId, CheckpointKind kind)
{
    switch (kind)
    {
    case CheckpointKind::Best:
        return (std::filesystem::path(outputDir) / (modelId + "_best.pt")).string();
    case CheckpointKind::Last:
        return (std::filesystem::path(outputDir) / (modelId + "_last.pt")).string();
    default:
        throw std::runtime_error("checkpointFilePath: unknown kind");
    }
}

std::vector<std::string> listCheckpointFiles(const std::string &outputDir, const std::string &modelId)
{
    // ファイル名は checkpointFilePath と同じ規則で作る(保存したファイルと消すファイルを必ず一致させるため)。
    // CheckpointKind を足したら、ここにも足す。
    std::vector<std::string> checkpointFiles;
    for (const CheckpointKind kind : {CheckpointKind::Best, CheckpointKind::Last})
    {
        const std::string path = checkpointFilePath(outputDir, modelId, kind);
        if (std::filesystem::exists(path))
        {
            checkpointFiles.push_back(path);
        }
    }

    return checkpointFiles;
}

std::string snapshotDirPath(const std::string &outputDir, const std::string &modelId)
{
    return (std::filesystem::path(outputDir) / "snapshots" / modelId).string();
}

std::string snapshotFilePath(const std::string &outputDir, const std::string &modelId, unsigned int epoch)
{
    char name[32];
    std::snprintf(name, sizeof(name), "e%05u.pt", epoch);
    return (std::filesystem::path(snapshotDirPath(outputDir, modelId)) / name).string();
}
