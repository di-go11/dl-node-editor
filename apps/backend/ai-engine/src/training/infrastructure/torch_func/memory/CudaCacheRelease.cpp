#include "CudaCacheRelease.hpp"

#include <c10/cuda/CUDACachingAllocator.h>

#include <exception>
#include <iostream>

namespace training::infrastructure::torch_func::cuda_process
{
    void releaseCudaCache()
    {
        try
        {
            c10::cuda::CUDACachingAllocator::emptyCache();
        }
        catch (const std::exception &e)
        {
            std::cerr << "releaseCudaCache() failed:" << e.what() << std::endl;
        }
    }
}