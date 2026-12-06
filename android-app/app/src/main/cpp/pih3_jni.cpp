#include <android/log.h>
#include <jni.h>
#include <memory>
#include <mutex>
#include <string>

#include "diffusion/pih3_diffusion.hpp"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "PiH3JNI", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PiH3JNI", __VA_ARGS__)

namespace {
std::mutex gEngineMutex;
MNN::DIFFUSION::PiH3Diffusion* gActiveEngine = nullptr;

std::string jstringToStdString(JNIEnv* env, jstring jstr) {
    if (!jstr) return "";
    const char* chars = env->GetStringUTFChars(jstr, nullptr);
    if (!chars) return "";
    std::string out(chars);
    env->ReleaseStringUTFChars(jstr, chars);
    return out;
}
} // namespace

extern "C" JNIEXPORT jboolean JNICALL
Java_com_example_pih3video_nativebridge_PiH3NativeBridge_nativeRunPiH3(
    JNIEnv* env,
    jobject /* thiz */,
    jstring jModelDir,
    jint backendType,
    jint modeOrdinal,
    jstring jPrompt,
    jstring jTextBinCachePath,
    jstring jFirstFramePath,
    jstring jLastFramePath,
    jstring jOutputDir,
    jint width,
    jint height,
    jint frames,
    jint steps,
    jint seed,
    jboolean enableAudio,
    jint ffnChunkSize,
    jobject listener) {

    using namespace MNN::DIFFUSION;

    std::string modelDir = jstringToStdString(env, jModelDir);
    PiH3Request req;
    req.mode = static_cast<PiH3Mode>(modeOrdinal);
    req.prompt = jstringToStdString(env, jPrompt);
    req.precomputedTextBinPath = jstringToStdString(env, jTextBinCachePath);
    req.firstFramePath = jstringToStdString(env, jFirstFramePath);
    req.lastFramePath = jstringToStdString(env, jLastFramePath);
    req.outputDir = jstringToStdString(env, jOutputDir);
    req.width = width;
    req.height = height;
    req.frames = frames;
    req.steps = steps;
    req.seed = seed;
    req.enableAudio = (enableAudio == JNI_TRUE);
    req.ffnChunkSize = ffnChunkSize;

    jclass listenerCls = listener ? env->GetObjectClass(listener) : nullptr;
    jmethodID onProgressMid = listenerCls
        ? env->GetMethodID(listenerCls, "onProgress", "(Ljava/lang/String;IIIIILjava/lang/String;)V")
        : nullptr;

    auto engine = std::make_unique<PiH3Diffusion>(
        modelDir, PI_H3, static_cast<MNNForwardType>(backendType), /*memoryMode=*/0);

    {
        std::lock_guard<std::mutex> lock(gEngineMutex);
        gActiveEngine = engine.get();
    }

    bool ok = false;
    if (engine->load()) {
        ok = engine->runPiH3(req, [&](const PiH3Progress& p) {
            if (listener && onProgressMid) {
                jstring jStage = env->NewStringUTF(p.stage.c_str());
                jstring jMsg = env->NewStringUTF(p.message.c_str());
                env->CallVoidMethod(
                    listener, onProgressMid,
                    jStage,
                    p.currentStep, p.totalSteps,
                    p.currentLayer, p.totalLayers,
                    p.overallPercent,
                    jMsg);
                env->DeleteLocalRef(jStage);
                env->DeleteLocalRef(jMsg);
            }
        });
    } else {
        LOGE("PiH3Diffusion::load() failed for modelDir=%s", modelDir.c_str());
    }

    {
        std::lock_guard<std::mutex> lock(gEngineMutex);
        if (gActiveEngine == engine.get()) {
            gActiveEngine = nullptr;
        }
    }

    LOGI("nativeRunPiH3 finished: ok=%d", ok ? 1 : 0);
    return ok ? JNI_TRUE : JNI_FALSE;
}

extern "C" JNIEXPORT void JNICALL
Java_com_example_pih3video_nativebridge_PiH3NativeBridge_nativeCancel(JNIEnv*, jobject) {
    std::lock_guard<std::mutex> lock(gEngineMutex);
    if (gActiveEngine) {
        LOGI("Cancelling active PiH3Diffusion task");
        gActiveEngine->cancel();
    }
}
