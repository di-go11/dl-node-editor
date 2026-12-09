#include "checkpoint/entities/CheckpointLocation.hpp"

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
