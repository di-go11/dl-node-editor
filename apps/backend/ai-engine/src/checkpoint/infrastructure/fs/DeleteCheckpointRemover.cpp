#include "DeleteCheckpointRemover.hpp"

#include <filesystem>

DeleteCheckpointRemover::DeleteCheckpointRemover() = default;

bool DeleteCheckpointRemover::removeCheckpointFiles(const std::string &checkpointFilePath) const
{
    try
    {
        std::filesystem::remove_all(checkpointFilePath);
        return true;
    }
    catch (const std::exception &e)
    {
        return false;
    }
}