#pragma once

#include "training/entities/domain_objects/stats/ModelStatsReport.hpp"

// 学習中に、層(ノード)ごとの勾配・重みの状態を集計する口。TorchModelTrainer が 1 エポックの中で次の順に呼ぶ:
//   beginEpoch() → [ (最後のバッチだけ beforeLastBatch()) → trainStep → afterBatch() ] × バッチ数 → endEpoch()
// 勾配は trainStep の後に残っている p.grad を読む(trainStep は変えない)。
class IModelStatsCollector
{
public:
    virtual ~IModelStatsCollector() = default;

    virtual void beginEpoch() = 0;
    // 最後のバッチの更新の前に呼ぶ。更新前の重みを複製し、afterBatch で更新比(update_ratio)を計算する
    virtual void beforeLastBatch() = 0;
    // trainStep の後に呼ぶ。勾配のノルムを足し込む(GPU のまま。CPU には読み出さない)
    virtual void afterBatch() = 0;
    // エポックの終わりに 1 回だけ呼ぶ。集計を CPU に読み出し、重みの統計を計算して返す
    virtual ModelStatsReport endEpoch() = 0;
};
