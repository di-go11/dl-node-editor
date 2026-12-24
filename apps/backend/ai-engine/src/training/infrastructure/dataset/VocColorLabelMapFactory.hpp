#pragma once

#include "training/entities/image/ColorLabelMap.hpp"

#include <string>
#include <vector>

// PASCAL VOCの標準カラーパレット(21クラス: 0=background, 1-20=物体クラス)から
// ColorLabelMapを構築するファクトリ。labelmap.txt等の外部ファイルには依存しない。
class VocColorLabelMapFactory
{
public:
    static ColorLabelMap create();
    // クラス名(クラス ID の順、21 個)。create() と同じ順に並ぶ
    static std::vector<std::string> classNames();
};
