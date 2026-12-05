#import "PiH3MetalBridge.h"

#include <cstdlib>
#include <memory>
#include <mutex>
#include <string>

#include <mach/mach.h>
#include <os/proc.h>

#include "diffusion/pih3_diffusion.hpp"

using namespace MNN::DIFFUSION;

@implementation PiH3MemorySnapshot
@end

@interface PiH3MetalBridge () {
    std::mutex _mu;
    std::unique_ptr<PiH3Diffusion> _activeEngine;
}
@end

@implementation PiH3MetalBridge

+ (instancetype)shared {
    static PiH3MetalBridge *instance = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        instance = [[PiH3MetalBridge alloc] init];
    });
    return instance;
}

- (BOOL)runPiH3WithModelDir:(NSString *)modelDir
                backendType:(NSInteger)backendType
                modeOrdinal:(NSInteger)modeOrdinal
                     prompt:(NSString *)prompt
             firstFramePath:(nullable NSString *)firstFramePath
              lastFramePath:(nullable NSString *)lastFramePath
                textBinPath:(nullable NSString *)textBinPath
                  outputDir:(NSString *)outputDir
                      width:(NSInteger)width
                     height:(NSInteger)height
                     frames:(NSInteger)frames
                      steps:(NSInteger)steps
                       seed:(NSInteger)seed
                enableAudio:(BOOL)enableAudio
               ffnChunkSize:(NSInteger)ffnChunkSize
            progressHandler:(nullable PiH3ProgressBlock)progressHandler {
    @autoreleasepool {
        // Optional precomputed text_embeds .bin bypasses 2.85 GB Qwen3-VL-4B peak on 6 GB iPhones
        if (textBinPath != nil && textBinPath.length > 0) {
            setenv("PIH3_TEXT_EMBEDS_BIN", textBinPath.UTF8String, 1);
        } else {
            unsetenv("PIH3_TEXT_EMBEDS_BIN");
        }

        auto backend = static_cast<MNNForwardType>(backendType);
        auto engine = std::make_unique<PiH3Diffusion>(
            std::string(modelDir.UTF8String),
            PI_H3,
            backend,
            2 /* Memory_Low for iOS Jetsam headroom */
        );

        {
            std::lock_guard<std::mutex> lk(_mu);
            _activeEngine = std::move(engine);
        }

        PiH3Diffusion *rawPtr = nullptr;
        {
            std::lock_guard<std::mutex> lk(_mu);
            rawPtr = _activeEngine.get();
        }
        if (!rawPtr || !rawPtr->load()) {
            std::lock_guard<std::mutex> lk(_mu);
            _activeEngine.reset();
            return NO;
        }

        PiH3Request req;
        switch (modeOrdinal) {
            case 1: req.mode = PiH3Mode::I2VA; break;
            case 2: req.mode = PiH3Mode::FL2VA; break;
            default: req.mode = PiH3Mode::T2VA; break;
        }
        req.prompt = prompt ? std::string(prompt.UTF8String) : "";
        req.firstFramePath = (firstFramePath && firstFramePath.length > 0) ? std::string(firstFramePath.UTF8String) : "";
        req.lastFramePath = (lastFramePath && lastFramePath.length > 0) ? std::string(lastFramePath.UTF8String) : "";
        req.outputDir = std::string(outputDir.UTF8String);
        req.width = static_cast<int>(width);
        req.height = static_cast<int>(height);
        req.frames = static_cast<int>(frames);
        req.steps = static_cast<int>(steps);
        req.seed = static_cast<int>(seed);
        req.enableAudio = enableAudio ? true : false;
        req.ffnChunkSize = static_cast<int>(ffnChunkSize);

        bool ok = rawPtr->runPiH3(req, [progressHandler](const PiH3Progress &p) {
            if (!progressHandler) return;
            NSString *stage = [NSString stringWithUTF8String:p.stage.c_str()] ?: @"";
            NSString *msg = [NSString stringWithUTF8String:p.message.c_str()] ?: @"";
            progressHandler(stage, p.currentStep, p.totalSteps, p.currentLayer, p.totalLayers, p.overallPercent, msg);
        });

        {
            std::lock_guard<std::mutex> lk(_mu);
            _activeEngine.reset();
        }
        return ok ? YES : NO;
    }
}

- (void)cancel {
    std::lock_guard<std::mutex> lk(_mu);
    if (_activeEngine) {
        _activeEngine->cancel();
    }
}

+ (PiH3MemorySnapshot *)currentMemorySnapshot {
    PiH3MemorySnapshot *snap = [[PiH3MemorySnapshot alloc] init];
    constexpr double kGb = 1024.0 * 1024.0 * 1024.0;

    task_vm_info_data_t vmInfo;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vmInfo, &count) == KERN_SUCCESS) {
        snap.physFootprintGb = static_cast<double>(vmInfo.phys_footprint) / kGb;
    }

#if TARGET_OS_IPHONE && !TARGET_OS_SIMULATOR
    snap.availableHeadroomGb = static_cast<double>(os_proc_available_memory()) / kGb;
#else
    snap.availableHeadroomGb = 8.0;
#endif
    snap.totalDeviceRamGb = static_cast<double>([NSProcessInfo processInfo].physicalMemory) / kGb;
    return snap;
}

@end
