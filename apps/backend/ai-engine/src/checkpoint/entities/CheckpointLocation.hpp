#pragma once

#include <string>

// checkpoint ファイルの置き場の規則。学習(保存・再開)と、今後の削除・推論が同じ規則を使うため、
// training の外に置く。この規則を知ってよいのは C++ 側だけ(Rust は model_id で指すだけ)。

// どの checkpoint ファイルを指すか。
enum class CheckpointKind
{
    Best, // ベストモデル更新時に書く
    Last, // 中断・再開用に直近のエポックを書く
};

// <outputDir>/<modelId>_best.pt または <outputDir>/<modelId>_last.pt を返す。
std::string checkpointFilePath(const std::string &outputDir, const std::string &modelId, CheckpointKind kind);
