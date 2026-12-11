#pragma once

#include <string>

struct RemoveResult
{
    bool success = false;
    std::string message; // success が false のときの原因
};