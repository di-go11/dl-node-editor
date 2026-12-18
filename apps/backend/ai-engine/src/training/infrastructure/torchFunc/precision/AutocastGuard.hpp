#pragma once

#include <ATen/autocast_mode.h>

class AutocastGuard
{
public:
    explicit AutocastGuard(bool enable);
    ~AutocastGuard();

    AutocastGuard(const AutocastGuard &) = delete;
    AutocastGuard &operator=(const AutocastGuard &) = delete;

private:
    bool _enabled;
    bool _prevEnabled = false;
    at::ScalarType _prevDtype = at::kBFloat16;
};