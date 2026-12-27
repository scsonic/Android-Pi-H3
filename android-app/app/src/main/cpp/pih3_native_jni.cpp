#include <jni.h>
#include <android/log.h>
#include <atomic>
#include <fstream>
#include <string>
#include <vector>

#include "pih3/dwd_decoder.h"
#include "pih3/h3_model.h"
#include "pih3/opencl_runtime.h"
#include "pih3/thread_pool.h"

#define LOGI(...) __android_log_print(ANDROID_LOG_INFO, "PiH3NativeJNI", __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, "PiH3NativeJNI", __VA_ARGS__)

namespace {
std::atomic<bool> g_cancel_requested{false};

std::string j2s(JNIEnv* env, jstring s) {
    if (!s) return "";
    const char* c = env->GetStringUTFChars(s, nullptr);
    std::string out(c ? c : "");
    if (c) env->ReleaseStringUTFChars(s, c);
    return out;
}
} // namespace

extern "C" {

JNIEXPORT void JNICALL
Java_com_example_pih3video_engine_TelaNativeEngine_nativeCancel(JNIEnv*, jobject) {
    g_cancel_requested.store(true);
}

JNIEXPORT jstring JNICALL
Java_com_example_pih3video_engine_TelaNativeEngine_nativeHardwareSummary(JNIEnv* env, jobject) {
    auto& cl = pih3::OpenCLRuntime::global();
    std::string summary = "ARM64 i8mm/SDOT (" + std::to_string(pih3::ThreadPool::global().num_threads()) +
                          " threads) + OpenCL: " + (cl.available() ? cl.device_name() : "Unavailable");
    return env->NewStringUTF(summary.c_str());
}

JNIEXPORT jboolean JNICALL
Java_com_example_pih3video_engine_TelaNativeEngine_nativeRunStreamingDiT(
    JNIEnv* env, jobject,
    jstring jCheckpointPath,
    jstring jAdapterPath,
    jstring jDwdPath,
    jstring jTextBinPath,
    jstring jCondLatentPath,
    jstring jOutDir,
    jint variantId,     // 0=PiH3_2Step, 1=PiH3_4Step, 2=Ref2VA_4Step
    jint backendId,     // 0=NeonI8mm, 1=OpenCL, 2=HybridHetero
    jint attnModeId,    // 0=Flash2, 1=SageInt8, 2=SparkSparse, 3=SparkSage
    jint stepCacheId,   // 0=Off, 1=TeaCache, 2=TaylorSeer, 3=LiteCa
    jboolean enableCodecOpsd,
    jint width,
    jint height,
    jint frames,
    jint steps,
    jint seed,
    jobject progressListener) {

    g_cancel_requested.store(false);
    const std::string ckpt = j2s(env, jCheckpointPath);
    const std::string adapter = j2s(env, jAdapterPath);
    const std::string dwdPath = j2s(env, jDwdPath);
    const std::string textBinPath = j2s(env, jTextBinPath);
    const std::string condPath = j2s(env, jCondLatentPath);
    const std::string outDir = j2s(env, jOutDir);
    LOGI("Loading Tela W4A8 checkpoint: %s (adapter=%s, dwd=%s)", ckpt.c_str(), adapter.c_str(), dwdPath.c_str());

    try {
        pih3::H3StreamingDiT dit(ckpt, adapter);
        if (!dit.is_valid()) {
            LOGE("Invalid Tela W4A8 safetensors checkpoint: %s", ckpt.c_str());
            return JNI_FALSE;
        }

        pih3::H3RunConfig cfg;
        cfg.variant = static_cast<pih3::ModelVariant>(variantId);
        cfg.backend = static_cast<pih3::ComputeBackend>(backendId);
        cfg.attn.mode = static_cast<pih3::AttnMode>(attnModeId);
        cfg.step_cache = static_cast<pih3::StepCacheMode>(stepCacheId);
        // Enable balanced Spectral Tracing (0.75x -> 1.0x 2D DCT-II) automatically for long 5s or HD videos
        cfg.spectral = (frames >= 60 || (width * height >= 960 * 544))
                           ? pih3::SpectralMode::On
                           : pih3::SpectralMode::Off;
        cfg.enable_codecopsd = (enableCodecOpsd == JNI_TRUE);
        cfg.width = width;
        cfg.height = height;
        cfg.frames = frames;
        cfg.steps = steps;
        cfg.seed = seed;

        jmethodID onProgress = nullptr;
        if (progressListener) {
            jclass cls = env->GetObjectClass(progressListener);
            onProgress = env->GetMethodID(cls, "onProgress", "(IIIILjava/lang/String;)V");
        }

        int text_len = 64;
        std::vector<float> text_embeds(static_cast<std::size_t>(text_len) * pih3::kH3TextDim, 0.01f);
        if (!textBinPath.empty()) {
            std::ifstream tfs(textBinPath, std::ios::binary);
            std::int32_t thdr[2] = {0, 0};
            if (tfs.read(reinterpret_cast<char*>(thdr), sizeof(thdr)) &&
                thdr[0] > 0 && thdr[1] == pih3::kH3TextDim) {
                text_len = thdr[0];
                text_embeds.resize(static_cast<std::size_t>(text_len) * pih3::kH3TextDim);
                tfs.read(reinterpret_cast<char*>(text_embeds.data()),
                         static_cast<std::streamsize>(text_embeds.size() * sizeof(float)));
            }
        }

        std::vector<float> cond_latents;
        std::vector<int> cond_indices;
        if (!condPath.empty()) {
            std::ifstream cfs(condPath, std::ios::binary);
            std::int32_t chdr[3] = {0, 0, 0};
            if (cfs.read(reinterpret_cast<char*>(chdr), sizeof(chdr)) &&
                chdr[0] > 0 && chdr[1] > 0 && chdr[2] == pih3::kH3VideoPatchDim) {
                cond_indices = {0};
                cond_latents.resize(static_cast<std::size_t>(chdr[0]) * chdr[1] * pih3::kH3VideoPatchDim);
                cfs.read(reinterpret_cast<char*>(cond_latents.data()),
                         static_cast<std::streamsize>(cond_latents.size() * sizeof(float)));
            }
        }
        std::vector<float> vid_feat, vid_lat, aud_out;

        bool ok = dit.denoise(
            cfg, text_embeds, text_len, cond_latents, cond_indices, vid_feat, vid_lat, aud_out,
            [&](const pih3::H3Progress& p) {
                if (progressListener && onProgress) {
                    jstring msg = env->NewStringUTF(p.message.c_str());
                    env->CallVoidMethod(progressListener, onProgress, p.step, p.total_steps, p.layer, p.total_layers, msg);
                    env->DeleteLocalRef(msg);
                }
            });
        if (!ok || g_cancel_requested.load()) return JNI_FALSE;

        std::string effDwdPath = dwdPath;
        if (effDwdPath.empty() && dit.has_dwd()) {
            effDwdPath = ckpt;
        }
        if (!effDwdPath.empty() && !outDir.empty() && !vid_feat.empty()) {
            if (progressListener && onProgress) {
                jstring msg = env->NewStringUTF("SolH3DWDHead decoding RGB frames on-device...");
                env->CallVoidMethod(progressListener, onProgress, steps, steps, 50, 50, msg);
                env->DeleteLocalRef(msg);
            }
            pih3::SolH3DwdDecoder dwd(effDwdPath);
            if (dwd.is_valid()) {
                const int aligned_f = pih3::align_h3_frames(frames);
                const int t_lat = pih3::h3_video_latent_t(aligned_f);
                const int h_tok = std::max(1, height / 32);
                const int w_tok = std::max(1, width / 32);
                float t_emb[8] = {0};
                dit.lookup_final_t_emb(steps, t_emb);
                int saved = dwd.decode_to_ppm(vid_feat, t_lat, h_tok, w_tok, t_emb, outDir);
                LOGI("SolH3DWDHead decoded %d RGB frames to %s", saved, outDir.c_str());
                return saved > 0 ? JNI_TRUE : JNI_FALSE;
            }
        }
        return JNI_TRUE;
    } catch (const std::exception& e) {
        LOGE("TelaNativeEngine exception: %s", e.what());
        return JNI_FALSE;
    }
}

} // extern "C"
