#include "api/grpc/GrpcApp.hpp"

#include "api/grpc/CapabilitiesServiceImpl.hpp"
#include "api/grpc/GrpcServer.hpp"
#include "api/grpc/TrainingServiceImpl.hpp"
#include "api/grpc/CheckpointServiceImpl.hpp"
#include "api/grpc/WeightAnalysisServiceImpl.hpp"
#include "training/TrainingJob.hpp"
#include "training/WeightAnalysisJob.hpp"
#include "training/adapters/impl/TrainingJobManager.hpp"
#include "training/infrastructure/torch_func/CudaCapabilityProvider.hpp"
#include "training/infrastructure/torch_func/SeedApplier.hpp"
#include "training/infrastructure/serve/TrainingRuntimeConfig.hpp"
#include "training/infrastructure/torch_func/memory/CudaCacheRelease.hpp"

#include <atomic>
#include <iostream>

namespace
{
    // 学習の実行環境の設定(checkpoint の保存先・画像読み込みのスレッド数など)。環境変数から読む。
    TrainingRuntimeConfig loadServerEnv()
    {
        TrainingRuntimeConfig config;
        // 環境変数から得られるのはC言語の文字列(末尾が"\0"のchar*型)
        if (const char *raw = std::getenv("AI_ENGINE_LOAD_IMAGE_THREADS"))
        {
            if (!config.setImageLoadThreadCount(raw))
            {
                std::cerr << "AI_ENGINE_LOAD_IMAGE_THREADS is invalid: \"" << raw
                          << "\". Using default (" << config.imageLoadThreadCount << ")" << std::endl;
            }
        }

        // checkpoint(重みファイル)の保存先。学習の保存・再開と、checkpoint の削除が同じ値を使う。
        // 未設定・空なら既定値("models"。起動したディレクトリからの相対パス)のまま。
        if (const char *raw = std::getenv("AI_ENGINE_CHECKPOINT_DIR"))
        {
            if (*raw != '\0')
            {
                config.checkpointOutputDirPath = raw;
            }
        }
        std::cerr << "checkpoint dir: " << config.checkpointOutputDirPath << std::endl;

        return config;
    }

    bool isCuda(const ComputeDeviceType &device)
    {
        return device == ComputeDeviceType::Cuda;
    }
    namespace cuda_process = training::infrastructure::torch_func::cuda_process;
}

void runGrpcServer()
{
    CudaCapabilityProvider provider;
    CapabilitiesServiceImpl capabilitiesService(provider);

    const TrainingRuntimeConfig trainingRuntimeConfig = loadServerEnv();
    // 重みの解析(軌跡・損失ランドスケープ)の実行中は true。その間は学習を始めない(GPU とメモリを取り合わないため)
    std::atomic<bool> analysisBusy{false};
    TrainingJobManager jobManager(
        [trainingRuntimeConfig](const StartTrainingCommand &command, const std::shared_ptr<ITrainingProgressObserver> &progressObserver, const TrainingStopToken *stopToken)
        {
            const auto releaseCache = [&command]
            {
                if (isCuda(command.device.type))
                {
                    cuda_process::releaseCudaCache();
                }
            };

            SeedApplier seedApplier;

            try
            {
                auto result = runTrainingJob(trainingRuntimeConfig, command, progressObserver, seedApplier, stopToken);
                releaseCache(); // 成功
                return result;
            }
            catch (...)
            {
                releaseCache(); // 失敗
                throw;
            }
        },
        // 再開できない依頼は、学習スレッドを起動する前に弾いて StartTraining の応答で返す。
        [trainingRuntimeConfig, &analysisBusy](const StartTrainingCommand &command)
        {
            if (analysisBusy.load())
            {
                throw TrainingJobBusyError("重みの解析を実行中です。終わってから学習を始めてください");
            }
            checkTrainingJobPreconditions(trainingRuntimeConfig, command);
        });
    TrainingServiceImpl trainingService(jobManager);

    CheckpointServiceImpl checkpointService(trainingRuntimeConfig.checkpointOutputDirPath);

    const std::string checkpointDir = trainingRuntimeConfig.checkpointOutputDirPath;
    WeightAnalysisServiceImpl weightAnalysisService(
        [checkpointDir](const WeightAnalysisTarget &target)
        {
            return computeWeightTrajectory(checkpointDir, target);
        },
        [trainingRuntimeConfig, checkpointDir](const StartTrainingCommand &command, const WeightAnalysisTarget &target,
                                               const LossLandscapeOptions &options)
        {
            struct ReleaseCache
            {
                bool cuda;
                ~ReleaseCache()
                {
                    if (cuda)
                    {
                        cuda_process::releaseCudaCache();
                    }
                }
            } release{isCuda(command.device.type)};
            return computeLossLandscape(trainingRuntimeConfig, checkpointDir, command, target, options);
        },
        [&jobManager]
        {
            return jobManager.hasRunningJob();
        },
        analysisBusy);
    GrpcServer server("0.0.0.0:50051",
                      {&capabilitiesService, &trainingService, &checkpointService, &weightAnalysisService});
    server.run();
}
