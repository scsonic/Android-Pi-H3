#ifndef PiH3MetalBridge_h
#define PiH3MetalBridge_h

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

typedef void (^PiH3ProgressBlock)(NSString *stage,
                                  NSInteger currentStep,
                                  NSInteger totalSteps,
                                  NSInteger currentLayer,
                                  NSInteger totalLayers,
                                  NSInteger overallPercent,
                                  NSString *message);

@interface PiH3MemorySnapshot : NSObject
@property (nonatomic, assign) double physFootprintGb;
@property (nonatomic, assign) double availableHeadroomGb;
@property (nonatomic, assign) double totalDeviceRamGb;
@end

@interface PiH3MetalBridge : NSObject

+ (instancetype)shared;

/// Runs pi-H3 1.5 strict 1-layer streaming inference on iOS Metal (or CPU).
/// @param backendType 1 = Metal (recommended), 0 = CPU
/// @param modeOrdinal 0 = T2VA, 1 = I2VA, 2 = FL2VA
/// @param textBinPath Optional path to precomputed text_embeds .bin (drops peak RAM to ~1.9 GB on 6 GB iPhones!)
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
            progressHandler:(nullable PiH3ProgressBlock)progressHandler;

/// Requests cooperative cancellation between layers.
- (void)cancel;

/// Returns live iOS Jetsam memory telemetry (phys_footprint + os_proc_available_memory).
+ (PiH3MemorySnapshot *)currentMemorySnapshot;

@end

NS_ASSUME_NONNULL_END

#endif /* PiH3MetalBridge_h */
