#include "training/application/impl/SnapshotSchedule.hpp"

SnapshotSchedule::SnapshotSchedule(const SnapshotConfig &config, unsigned int totalEpochs)
    : _config(config), _totalEpochs(totalEpochs)
{
}

bool SnapshotSchedule::isPowerOfTwo(unsigned int value)
{
    return value != 0u && (value & (value - 1u)) == 0u;
}

SnapshotReasons SnapshotSchedule::atStart() const
{
    SnapshotReasons reasons;
    reasons.isInit = _config.policy != SnapshotPolicy::None;
    return reasons;
}

SnapshotReasons SnapshotSchedule::afterEpoch(unsigned int epoch, bool bestUpdated) const
{
    SnapshotReasons reasons;
    if (_config.policy == SnapshotPolicy::None)
    {
        return reasons;
    }
    reasons.isFixed = isPowerOfTwo(epoch) || epoch == _totalEpochs;
    if (_config.policy == SnapshotPolicy::FixedAndBest && bestUpdated)
    {
        reasons.isBest = !_lastBestSaved.has_value() || epoch >= *_lastBestSaved + _config.bestMinInterval;
    }
    return reasons;
}

void SnapshotSchedule::markBestSaved(unsigned int epoch)
{
    _lastBestSaved = epoch;
}
