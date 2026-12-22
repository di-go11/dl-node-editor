#pragma once

#include "checkpoint/entities/CheckpointKind.hpp"

#include <string>
#include <vector>

// checkpoint ファイルの置き場の規則。学習(保存・再開)と、今後の削除・推論が同じ規則を使うため、
// training の外に置く。この規則を知ってよいのは C++ 側だけ(Rust は model_id で指すだけ)。
// ファイルシステム上の置き方(パス・拡張子)なので infrastructure に置く。

// <outputDir>/<modelId>_best.pt または <outputDir>/<modelId>_last.pt を返す。
std::string checkpointFilePath(const std::string &outputDir, const std::string &modelId, CheckpointKind kind);

// modelId の checkpoint ファイルのうち、実際にあるものだけのパスを返す(Best, Last の順)。
std::vector<std::string> listCheckpointFiles(const std::string &outputDir, const std::string &modelId);

// 重みのスナップショットの置き場: <outputDir>/snapshots/<modelId>/
std::string snapshotDirPath(const std::string &outputDir, const std::string &modelId);

// <outputDir>/snapshots/<modelId>/e<epoch を 5 桁>.pt(epoch は終了したエポック数。初期の重みは 0)
std::string snapshotFilePath(const std::string &outputDir, const std::string &modelId, unsigned int epoch);
