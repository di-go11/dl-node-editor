#include "AutocastGuard.hpp"

AutocastGuard::AutocastGuard(bool enable) : _enabled(enable)
{
    if (!_enabled)
        return;
    _prevEnabled = at::autocast::is_autocast_enabled(at::kCUDA);
    _prevDtype = at::autocast::get_autocast_dtype(at::kCUDA);
    at::autocast::set_autocast_dtype(at::kCUDA, at::kBFloat16);
    at::autocast::set_autocast_enabled(at::kCUDA, true);
}

AutocastGuard::~AutocastGuard()
{
    if (!_enabled)
        return;
    at::autocast::set_autocast_enabled(at::kCUDA, _prevEnabled);
    at::autocast::set_autocast_dtype(at::kCUDA, _prevDtype);
    at::autocast::clear_cache();
}