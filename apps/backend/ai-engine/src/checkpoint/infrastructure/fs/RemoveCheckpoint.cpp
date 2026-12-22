#include "RemoveCheckpoint.hpp"

#include <filesystem>
#include <system_error>

// checkpoint ファイルを1つ消す。ディレクトリごと消さないよう remove_all ではなく remove を使う。
// ファイルがなければ何もせず成功にする(削除は冪等)。
RemoveResult RemoveCheckpoint::removeCheckpointFiles(const std::string &checkpointFilePath) const
{
    std::error_code ec;
    std::filesystem::remove(checkpointFilePath, ec);
    if (ec)
    {
        // ファイルパスや OS のエラー文は応答に出さない(別の文章に変換する処理は後で入れる)
        return {false, "failed to remove"};
    }
    return {true, ""};
}

// スナップショットのディレクトリ(snapshots/<model_id>/)を中身ごと消す。なければ何もせず成功にする(削除は冪等)。
RemoveResult RemoveCheckpoint::removeDirectory(const std::string &directoryPath) const
{
    std::error_code ec;
    std::filesystem::remove_all(directoryPath, ec);
    if (ec)
    {
        return {false, "failed to remove"};
    }
    return {true, ""};
}
