#pragma once

#include "training/application/interfaces/ITimeRecorder.hpp"
#include "training/entities/domain_objects/ProcessTimeSpan.hpp"

class NullTimeRecorder : public ITimeRecorder
{
public:
    void record(const ProcessTimeSpan &timeSpan) override;
};