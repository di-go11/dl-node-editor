#pragma once

// どの checkpoint を指すか。保存の仕方(ファイル名・拡張子)は infrastructure/fs/CheckpointLocation が持つ。
enum class CheckpointKind
{
    Best, // ベストモデル更新時に書く
    Last, // 中断・再開用に直近のエポックを書く
};
