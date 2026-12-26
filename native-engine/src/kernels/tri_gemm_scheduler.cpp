#include "pih3/tri_gemm_scheduler.h"
#include "pih3/dtypes.h"
#include "pih3/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

#if defined(__ANDROID__) || (defined(__unix__) && !defined(__APPLE__))
#include <dlfcn.h>
#include <sys/stat.h>
#endif

#if defined(__ANDROID__) && defined(PIH3_HAS_QNN)
#include "QnnBackend.h"
#include "QnnCommon.h"
#include "QnnContext.h"
#include "QnnDevice.h"
#include "QnnGraph.h"
#include "QnnInterface.h"
#include "QnnLog.h"
#include "QnnOpDef.h"
#include "QnnTensor.h"
#include "QnnTypes.h"
#include "HTP/QnnHtpDevice.h"
#include "HTP/QnnHtpPerfInfrastructure.h"
#endif

namespace pih3 {

TriGemmScheduler::TriGemmScheduler() {
    // Initial empirically tuned priors for Snapdragon 8 Gen 2 (QCS8550):
    // When NPU is absent (r_npu=0), defaults directly to our verified Vulkan W4A8 + ARM64 SDOT split!
    states_[static_cast<int>(LinearShapeId::Qkv)]     = {0.0f, 0.74f, 0.26f, 0};
    states_[static_cast<int>(LinearShapeId::OutProj)] = {0.0f, 0.74f, 0.26f, 0};
    states_[static_cast<int>(LinearShapeId::Fc1)]     = {0.0f, 0.76f, 0.24f, 0};
    states_[static_cast<int>(LinearShapeId::Fc2)]     = {0.0f, 0.79f, 0.21f, 0};
}

TriGemmScheduler& TriGemmScheduler::global() {
    static TriGemmScheduler sched;
    return sched;
}

void TriGemmScheduler::set_capabilities(bool has_npu, bool has_vulkan, int total_cpu_threads) {
    std::lock_guard<std::mutex> lk(mu_);
    has_npu_ = has_npu;
    has_vulkan_ = has_vulkan;
    total_cpu_threads_ = std::max(1, total_cpu_threads);
    for (auto& st : states_) {
        if (has_npu_ && has_vulkan_) {
            // Empirical QCS8550 prior (Hexagon V73 4.2 TOPS + Adreno 740 0.44 TOPS + ARM64 SDOT 0.15 TOPS)
            // Dynamically refined per-shape via EMA!
            st.r_npu = 0.80f;
            st.r_gpu = 0.15f;
            st.r_cpu = 0.05f;
        } else if (has_npu_) {
            st.r_npu = 0.90f;
            st.r_gpu = 0.00f;
            st.r_cpu = 0.10f;
        } else if (has_vulkan_) {
            st.r_npu = 0.00f;
            const float sum = st.r_gpu + st.r_cpu;
            if (sum > 1e-4f) {
                st.r_gpu /= sum;
                st.r_cpu /= sum;
            } else {
                st.r_gpu = 0.76f;
                st.r_cpu = 0.24f;
            }
        } else {
            st.r_npu = 0.0f;
            st.r_gpu = 0.0f;
            st.r_cpu = 1.0f;
        }
    }
}

void TriGemmScheduler::set_cpu_headroom(float headroom_frac) {
    std::lock_guard<std::mutex> lk(mu_);
    cpu_headroom_ = std::clamp(headroom_frac, 0.0f, 0.50f);
}

TriSplit TriGemmScheduler::plan(LinearShapeId shape, int M) const {
    std::lock_guard<std::mutex> lk(mu_);
    TriSplit sp;
    // Reserve >= 10% CPU capacity for Vulkan/QNN host dispatch, RingFeeder prefetch, and OS
    sp.cpu_threads = std::max(1, static_cast<int>(std::floor(total_cpu_threads_ * (1.0f - cpu_headroom_) + 1e-4f)));

    // Optional fixed-ratio override for A/B sweeps: PIH3_TRI_RATIO="npu,gpu,cpu" (e.g. "1.0,0.0,0.0")
    float r_npu = states_[static_cast<int>(shape)].r_npu;
    float r_gpu = states_[static_cast<int>(shape)].r_gpu;
    float r_cpu = states_[static_cast<int>(shape)].r_cpu;
    bool fixed_override = false;
    if (const char* env_r = std::getenv("PIH3_TRI_RATIO")) {
        float rn = 0.0f, rg = 0.0f, rc = 0.0f;
        if (std::sscanf(env_r, "%f,%f,%f", &rn, &rg, &rc) == 3) {
            float s = rn + rg + rc;
            if (s > 1e-5f) {
                r_npu = has_npu_ ? (rn / s) : 0.0f;
                r_gpu = has_vulkan_ ? (rg / s) : 0.0f;
                r_cpu = rc / s;
                fixed_override = true;
            }
        }
    }

    if (M < 128 || (!has_npu_ && !has_vulkan_)) {
        if (has_npu_ && fixed_override && r_npu >= 0.99f) {
            sp.m_npu = M;
        } else if (has_vulkan_ && M >= 32) {
            sp.m_gpu = M;
        } else {
            sp.m_cpu = M;
        }
        return sp;
    }

    int rem = M;
    constexpr int kTileM = QnnHtpRuntime::kTileM;

    // 1. NPU slice: supports 100% NPU (pads tail < 512 inside QnnHtpRuntime) or 512-aligned hybrid tiles
    if (has_npu_ && r_npu >= 0.99f) {
        sp.m_npu = M;
        return sp;
    }
    if (has_npu_ && r_npu > 0.01f && rem >= kTileM) {
        int want_npu = static_cast<int>(std::lround(M * r_npu));
        int tiles = std::max(1, (want_npu + kTileM / 2) / kTileM);
        sp.m_npu = std::min(rem / kTileM, tiles) * kTileM;
        rem -= sp.m_npu;
    }

    // 2. Vulkan GPU slice (aligned to 4-row M4N2 register tiles)
    if (has_vulkan_ && r_gpu > 0.01f && rem > 0) {
        if (r_cpu <= 0.005f) {
            sp.m_gpu = rem; // GPU takes 100% of remaining rows (CPU=0)
            rem = 0;
        } else {
            const float denom = r_gpu + r_cpu * (1.0f - cpu_headroom_);
            const float gpu_share = (denom > 1e-5f) ? (r_gpu / denom) : 1.0f;
            int want_gpu = static_cast<int>(std::lround(rem * gpu_share));
            sp.m_gpu = std::min(rem, want_gpu & ~3);
            rem -= sp.m_gpu;
        }
    }

    // 3. Remaining rows go to ARM64 CPU SDOT/i8mm
    sp.m_cpu = rem;
    return sp;
}

void TriGemmScheduler::record_timing(LinearShapeId shape, const TriSplit& split,
                                     double npu_ms, double gpu_ms, double cpu_ms) {
    std::lock_guard<std::mutex> lk(mu_);
    auto& st = states_[static_cast<int>(shape)];

    // Estimate per-row throughput (rows/ms) for each active backend; damp CPU by (1 - cpu_headroom_)
    double v_npu = (has_npu_ && split.m_npu >= QnnHtpRuntime::kTileM && npu_ms > 0.5)
                       ? (split.m_npu / npu_ms) : 0.0;
    double v_gpu = (has_vulkan_ && split.m_gpu >= 64 && gpu_ms > 0.5)
                       ? (split.m_gpu / gpu_ms) : 0.0;
    double v_cpu = (split.m_cpu >= 32 && cpu_ms > 0.5)
                       ? ((split.m_cpu / cpu_ms) * static_cast<double>(1.0f - cpu_headroom_)) : 0.0;

    const double v_tot = v_npu + v_gpu + v_cpu;
    if (v_tot <= 1e-9) return;

    constexpr float kAlpha = 0.25f;
    if (has_npu_ && v_npu > 0.0) st.r_npu = (1.0f - kAlpha) * st.r_npu + kAlpha * static_cast<float>(v_npu / v_tot);
    else if (!has_npu_) st.r_npu = 0.0f;

    if (has_vulkan_ && v_gpu > 0.0) st.r_gpu = (1.0f - kAlpha) * st.r_gpu + kAlpha * static_cast<float>(v_gpu / v_tot);
    if (v_cpu > 0.0) st.r_cpu = (1.0f - kAlpha) * st.r_cpu + kAlpha * static_cast<float>(v_cpu / v_tot);

    const float sum = st.r_npu + st.r_gpu + st.r_cpu;
    if (sum > 1e-5f) {
        st.r_npu /= sum;
        st.r_gpu /= sum;
        st.r_cpu /= sum;
    }
    st.samples++;
}

std::string TriGemmScheduler::summary() const {
    std::lock_guard<std::mutex> lk(mu_);
    char buf[256];
    const auto& q = states_[static_cast<int>(LinearShapeId::Qkv)];
    std::snprintf(buf, sizeof(buf),
                  "TriGemmScheduler(npu=%d, vk=%d, cpu_headroom=%.0f%% | QKV split=%.0f%%/%.0f%%/%.0f%%)",
                  has_npu_ ? 1 : 0, has_vulkan_ ? 1 : 0, cpu_headroom_ * 100.0f,
                  q.r_npu * 100.0f, q.r_gpu * 100.0f, q.r_cpu * 100.0f);
    return buf;
}

// ============================================================================
// Qualcomm Hexagon V73 NPU (QNN HTP) Production Execution Engine
// ============================================================================

#if defined(__ANDROID__) && defined(PIH3_HAS_QNN)

namespace {

using GetProvidersFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);

void qnn_err_cb(const char* fmt, QnnLog_Level_t level, uint64_t, va_list args) {
    if (level <= QNN_LOG_LEVEL_ERROR) {
        std::fprintf(stderr, "[QNN-HTP] ");
        std::vfprintf(stderr, fmt, args);
        std::fprintf(stderr, "\n");
    }
}

struct GraphSpec {
    const char* name;
    int K;
    int N_full;
    int N_tile;
    float out_range;
};

constexpr GraphSpec kSpecs[4] = {
    {"mm_qkv",  5376, 21504, 5376, 32.0f}, // 4 tiles of [512, 5376, 5376]
    {"mm_out",  7168,  5376, 5376, 32.0f}, // 1 tile  of [512, 7168, 5376]
    {"mm_fc1",  5376, 28672, 7168, 32.0f}, // 4 tiles of [512, 5376, 7168]
    {"mm_fc2", 14336,  5376, 5376, 48.0f}, // 1 tile  of [512,14336, 5376]
};

struct QnnCacheHeader {
    uint64_t magic;
    uint32_t version;
    uint32_t tile_m;
    uint32_t tensor_ids[4][3]; // [shape][0=in_a, 1=in_b, 2=out_c]
};
constexpr uint64_t kQnnCacheMagic = 0x3130435148334950ULL; // "PIH3QC01"

Qnn_Tensor_t make_u8_tensor(const char* name, Qnn_TensorType_t type,
                            uint32_t* dims, float scale, int32_t offset,
                            uint32_t id = 0) {
    Qnn_Tensor_t t = QNN_TENSOR_INIT;
    t.version = QNN_TENSOR_VERSION_1;
    t.v1.id = id;
    t.v1.name = name;
    t.v1.type = type;
    t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    t.v1.dataType = QNN_DATATYPE_UFIXED_POINT_8;
    t.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
    t.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
    t.v1.quantizeParams.scaleOffsetEncoding.scale = scale;
    t.v1.quantizeParams.scaleOffsetEncoding.offset = offset;
    t.v1.rank = 2;
    t.v1.dimensions = dims;
    t.v1.memType = QNN_TENSORMEMTYPE_RAW;
    t.v1.clientBuf.data = nullptr;
    t.v1.clientBuf.dataSize = 0;
    return t;
}

} // namespace

struct QnnHtpRuntime::Impl {
    void* lib_htp = nullptr;
    QNN_INTERFACE_VER_TYPE api{};
    Qnn_LogHandle_t log_h = nullptr;
    Qnn_BackendHandle_t backend = nullptr;
    Qnn_DeviceHandle_t device = nullptr;
    Qnn_ContextHandle_t ctx = nullptr;
    Qnn_GraphHandle_t graphs[4] = {nullptr, nullptr, nullptr, nullptr};
    uint32_t tensor_ids[4][3] = {};

    std::mutex exec_mu;

    // 1-entry per-linear unpacked N-tiled weight cache (amortizes unpack across all chunk_m calls!)
    const uint8_t* cached_qp = nullptr;
    int cached_N = 0;
    int cached_K = 0;
    int cached_n_tile = 0;
    std::vector<float> cached_b_scales;
    std::vector<std::vector<uint8_t>> cached_b_tiles;
    std::vector<uint8_t> scratch_c_u8;

    void prepare_weights(const uint8_t* q_packed, const uint16_t* w_scale_f16,
                         int N, int K, int n_tile) {
        if (cached_qp == q_packed && cached_N == N && cached_K == K && cached_n_tile == n_tile) {
            return; // 0.0 ms cache hit!
        }
        const int num_tiles = N / n_tile;
        const int num_groups = K / 256;
        cached_b_scales.resize(N);
        cached_b_tiles.resize(num_tiles);
        for (int t = 0; t < num_tiles; ++t) {
            cached_b_tiles[t].resize(static_cast<std::size_t>(K) * n_tile);
        }

        // Step 1: per-column max scale across K/256 groups (parallelized)
        ThreadPool::global().parallel_for(N, [&](int, int n0, int n1) {
            for (int n = n0; n < n1; ++n) {
                float mx = 1e-8f;
                for (int g = 0; g < num_groups; ++g) {
                    float s = std::fabs(fp16_to_f32(w_scale_f16[static_cast<std::size_t>(g) * N + n]));
                    if (s > mx) mx = s;
                }
                cached_b_scales[n] = mx * 8.0f;
            }
        });

        // Step 2: fast 16-entry LUT unpack .tgpu W4 [K/32, N, 16] -> N-tiled U8 [tile][K, n_tile]
        const int kb_total = K / 32;
        ThreadPool::global().parallel_for(kb_total, [&](int, int kb0, int kb1) {
            uint8_t lut[16];
            for (int kb = kb0; kb < kb1; ++kb) {
                const int g = kb / 8;
                const uint8_t* qp_row = q_packed + static_cast<std::size_t>(kb) * N * 16;
                const uint16_t* ws_row = w_scale_f16 + static_cast<std::size_t>(g) * N;
                for (int t = 0; t < num_tiles; ++t) {
                    uint8_t* tile_base = cached_b_tiles[t].data() + static_cast<std::size_t>(kb * 32) * n_tile;
                    const int n_off = t * n_tile;
                    for (int nl = 0; nl < n_tile; ++nl) {
                        const int n = n_off + nl;
                        const float mult = (fp16_to_f32(ws_row[n]) / cached_b_scales[n]) * 127.0f;
                        for (int q = 0; q < 16; ++q) {
                            int v = static_cast<int>(std::lrintf((q - 8) * mult)) + 128;
                            lut[q] = static_cast<uint8_t>(std::clamp(v, 1, 255));
                        }
                        const uint8_t* p16 = qp_row + static_cast<std::size_t>(n) * 16;
                        uint8_t* dst = tile_base + nl;
                        for (int b = 0; b < 16; ++b) {
                            const uint8_t byte = p16[b];
                            dst[static_cast<std::size_t>(b * 2) * n_tile]     = lut[byte & 0x0Fu];
                            dst[static_cast<std::size_t>(b * 2 + 1) * n_tile] = lut[byte >> 4];
                        }
                    }
                }
            }
        });

        cached_qp = q_packed;
        cached_N = N;
        cached_K = K;
        cached_n_tile = n_tile;
    }
};

QnnHtpRuntime::QnnHtpRuntime() {
    const char* dis = std::getenv("PIH3_DISABLE_NPU");
    if (dis && dis[0] == '1') {
        info_ = "Disabled via PIH3_DISABLE_NPU=1";
        return;
    }
    struct stat st{};
    const bool has_cdsp = (::stat("/dev/adsprpc-smd", &st) == 0) || (::stat("/dev/fastrpc-cdsp", &st) == 0);
    if (!has_cdsp) {
        info_ = "No Hexagon CDSP (/dev/adsprpc-smd) device";
        return;
    }

    auto* imp = new Impl();
    const char* env_lib = std::getenv("PIH3_QNN_LIB");
    const char* candidates[] = {
        env_lib ? env_lib : "",
        "/data/local/tmp/qnn_dsp/libQnnHtp.so",
        "/vendor/lib64/libQnnHtp.so",
        "libQnnHtp.so"
    };
    const char* loaded_path = nullptr;
    for (const char* path : candidates) {
        if (!path || !path[0]) continue;
        imp->lib_htp = ::dlopen(path, RTLD_NOW | RTLD_GLOBAL);
        if (imp->lib_htp) {
            loaded_path = path;
            break;
        }
    }
    if (!imp->lib_htp) {
        info_ = "libQnnHtp.so not found";
        delete imp;
        return;
    }

    auto get_providers = reinterpret_cast<GetProvidersFn>(::dlsym(imp->lib_htp, "QnnInterface_getProviders"));
    const QnnInterface_t** providers = nullptr;
    uint32_t num_providers = 0;
    if (!get_providers || get_providers(&providers, &num_providers) != QNN_SUCCESS || num_providers == 0) {
        info_ = "QnnInterface_getProviders failed";
        ::dlclose(imp->lib_htp);
        delete imp;
        return;
    }
    imp->api = providers[0]->QNN_INTERFACE_VER_NAME;

    imp->api.logCreate(qnn_err_cb, QNN_LOG_LEVEL_ERROR, &imp->log_h);
    if (imp->api.backendCreate(imp->log_h, nullptr, &imp->backend) != QNN_SUCCESS) {
        info_ = "QNN HTP backendCreate failed";
        ::dlclose(imp->lib_htp);
        delete imp;
        return;
    }
    imp->api.deviceCreate(imp->log_h, nullptr, &imp->device);

    // Enable sustained Hexagon V73 TURBO_PLUS Burst Performance Mode
    if (imp->device && imp->api.deviceGetInfrastructure) {
        QnnDevice_Infrastructure_t infra = nullptr;
        if (imp->api.deviceGetInfrastructure(&infra) == QNN_SUCCESS && infra) {
            auto* htp_infra = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(infra);
            if (htp_infra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
                uint32_t pcfg_id = 0;
                if (htp_infra->perfInfra.createPowerConfigId(0, 0, &pcfg_id) == QNN_SUCCESS) {
                    QnnHtpPerfInfrastructure_PowerConfig_t dcvs = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
                    dcvs.dcvsV3Config.contextId = pcfg_id;
                    dcvs.dcvsV3Config.setDcvsEnable = 1;
                    dcvs.dcvsV3Config.dcvsEnable = 0;
                    dcvs.dcvsV3Config.powerMode = QNN_HTP_PERF_INFRASTRUCTURE_POWERMODE_PERFORMANCE_MODE;
                    dcvs.dcvsV3Config.setSleepLatency = 1;
                    dcvs.dcvsV3Config.sleepLatency = 40;
                    dcvs.dcvsV3Config.setBusParams = 1;
                    dcvs.dcvsV3Config.busVoltageCornerMin = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
                    dcvs.dcvsV3Config.busVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
                    dcvs.dcvsV3Config.busVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
                    dcvs.dcvsV3Config.setCoreParams = 1;
                    dcvs.dcvsV3Config.coreVoltageCornerMin = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
                    dcvs.dcvsV3Config.coreVoltageCornerTarget = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
                    dcvs.dcvsV3Config.coreVoltageCornerMax = DCVS_VOLTAGE_VCORNER_TURBO_PLUS;
                    const QnnHtpPerfInfrastructure_PowerConfig_t* cfgs[] = {&dcvs, nullptr};
                    htp_infra->perfInfra.setPowerConfig(pcfg_id, cfgs);
                }
            }
        }
    }

    const char* cache_env = std::getenv("PIH3_QNN_CACHE");
    const std::string cache_path = (cache_env && cache_env[0]) ? cache_env : "/data/local/tmp/qnn_htp_v73_tile512.bin";
    bool loaded_cache = false;

    // Fast path: load pre-finalized Hexagon V73 context binary (< 100 ms!)
    if (FILE* f = std::fopen(cache_path.c_str(), "rb")) {
        QnnCacheHeader ch{};
        if (std::fread(&ch, sizeof(ch), 1, f) == 1 &&
            ch.magic == kQnnCacheMagic && ch.version == 1 && ch.tile_m == kTileM) {
            std::fseek(f, 0, SEEK_END);
            long total = std::ftell(f);
            long bin_sz = total - static_cast<long>(sizeof(ch));
            if (bin_sz > 0) {
                std::vector<uint8_t> bin(static_cast<std::size_t>(bin_sz));
                std::fseek(f, static_cast<long>(sizeof(ch)), SEEK_SET);
                if (std::fread(bin.data(), 1, bin.size(), f) == bin.size()) {
                    if (imp->api.contextCreateFromBinary(
                            imp->backend, imp->device, nullptr,
                            bin.data(), static_cast<Qnn_ContextBinarySize_t>(bin.size()),
                            &imp->ctx, nullptr) == QNN_SUCCESS) {
                        bool ok = true;
                        for (int i = 0; i < 4; ++i) {
                            if (imp->api.graphRetrieve(imp->ctx, kSpecs[i].name, &imp->graphs[i]) != QNN_SUCCESS) {
                                ok = false;
                                break;
                            }
                            for (int j = 0; j < 3; ++j) imp->tensor_ids[i][j] = ch.tensor_ids[i][j];
                        }
                        if (ok) loaded_cache = true;
                        else { imp->api.contextFree(imp->ctx, nullptr); imp->ctx = nullptr; }
                    }
                }
            }
        }
        std::fclose(f);
    }

    // One-time build path: finalize the 4 reusable N-tiled MiniMax-H3 graphs & save binary cache
    if (!loaded_cache) {
        if (imp->api.contextCreate(imp->backend, imp->device, nullptr, &imp->ctx) != QNN_SUCCESS) {
            info_ = "QNN HTP contextCreate failed";
            if (imp->device) imp->api.deviceFree(imp->device);
            imp->api.backendFree(imp->backend);
            ::dlclose(imp->lib_htp);
            delete imp;
            return;
        }
        bool ok = true;
        for (int i = 0; i < 4; ++i) {
            const auto& sp = kSpecs[i];
            if (imp->api.graphCreate(imp->ctx, sp.name, nullptr, &imp->graphs[i]) != QNN_SUCCESS) { ok = false; break; }
            uint32_t da[2] = {static_cast<uint32_t>(kTileM), static_cast<uint32_t>(sp.K)};
            uint32_t db[2] = {static_cast<uint32_t>(sp.K), static_cast<uint32_t>(sp.N_tile)};
            uint32_t dc[2] = {static_cast<uint32_t>(kTileM), static_cast<uint32_t>(sp.N_tile)};
            Qnn_Tensor_t ta = make_u8_tensor("in_a", QNN_TENSOR_TYPE_APP_WRITE, da, 1.0f / 127.0f, -128);
            Qnn_Tensor_t tb = make_u8_tensor("in_b", QNN_TENSOR_TYPE_APP_WRITE, db, 1.0f / 127.0f, -128);
            Qnn_Tensor_t tc = make_u8_tensor("out_c", QNN_TENSOR_TYPE_APP_READ, dc, sp.out_range / 127.0f, -128);
            if (imp->api.tensorCreateGraphTensor(imp->graphs[i], &ta) != QNN_SUCCESS ||
                imp->api.tensorCreateGraphTensor(imp->graphs[i], &tb) != QNN_SUCCESS ||
                imp->api.tensorCreateGraphTensor(imp->graphs[i], &tc) != QNN_SUCCESS) { ok = false; break; }
            imp->tensor_ids[i][0] = ta.v1.id;
            imp->tensor_ids[i][1] = tb.v1.id;
            imp->tensor_ids[i][2] = tc.v1.id;

            Qnn_Tensor_t ins[2] = {ta, tb};
            Qnn_Tensor_t outs[1] = {tc};
            Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
            op.version = QNN_OPCONFIG_VERSION_1;
            op.v1.name = "mm0";
            op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW;
            op.v1.typeName = QNN_OP_MAT_MUL;
            op.v1.numOfInputs = 2;
            op.v1.inputTensors = ins;
            op.v1.numOfOutputs = 1;
            op.v1.outputTensors = outs;
            if (imp->api.graphAddNode(imp->graphs[i], op) != QNN_SUCCESS ||
                imp->api.graphFinalize(imp->graphs[i], nullptr, nullptr) != QNN_SUCCESS) { ok = false; break; }
        }
        if (!ok) {
            info_ = "QNN HTP graphFinalize failed";
            imp->api.contextFree(imp->ctx, nullptr);
            if (imp->device) imp->api.deviceFree(imp->device);
            imp->api.backendFree(imp->backend);
            ::dlclose(imp->lib_htp);
            delete imp;
            return;
        }

        // Persist serialized context binary to disk for instant <100ms future startups
        Qnn_ContextBinarySize_t bin_sz = 0;
        if (imp->api.contextGetBinarySize && imp->api.contextGetBinary &&
            imp->api.contextGetBinarySize(imp->ctx, &bin_sz) == QNN_SUCCESS && bin_sz > 0) {
            std::vector<uint8_t> bin(bin_sz);
            Qnn_ContextBinarySize_t written = 0;
            if (imp->api.contextGetBinary(imp->ctx, bin.data(), bin_sz, &written) == QNN_SUCCESS && written > 0) {
                if (FILE* f = std::fopen(cache_path.c_str(), "wb")) {
                    QnnCacheHeader ch{kQnnCacheMagic, 1, kTileM, {}};
                    std::memcpy(ch.tensor_ids, imp->tensor_ids, sizeof(ch.tensor_ids));
                    std::fwrite(&ch, sizeof(ch), 1, f);
                    std::fwrite(bin.data(), 1, written, f);
                    std::fclose(f);
                }
            }
        }
    }

    imp->scratch_c_u8.resize(static_cast<std::size_t>(kTileM) * 7168);
    impl_ = imp;
    ready_ = true;
    info_ = std::string("Hexagon V73 HMX ACTIVE (") + loaded_path +
            (loaded_cache ? ", cached ctx)" : ", freshly finalized & cached)");
}

QnnHtpRuntime::~QnnHtpRuntime() {
    if (!impl_) return;
    if (impl_->ctx) impl_->api.contextFree(impl_->ctx, nullptr);
    if (impl_->device) impl_->api.deviceFree(impl_->device);
    if (impl_->backend) impl_->api.backendFree(impl_->backend);
    if (impl_->log_h) impl_->api.logFree(impl_->log_h);
    if (impl_->lib_htp) ::dlclose(impl_->lib_htp);
    delete impl_;
    impl_ = nullptr;
}

void QnnHtpRuntime::prewarm_weights(LinearShapeId shape,
                                    const std::uint8_t* q_packed, const std::uint16_t* w_scale_f16,
                                    int N, int K) {
    if (!ready_ || !impl_) return;
    const int sid = static_cast<int>(shape);
    if (sid < 0 || sid >= 4) return;
    const auto& sp = kSpecs[sid];
    if (K != sp.K || N != sp.N_full) return;
    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    impl_->prepare_weights(q_packed, w_scale_f16, N, K, sp.N_tile);
}

bool QnnHtpRuntime::run_u8_rows(LinearShapeId shape,
                                const std::uint8_t* a_u8, const float* a_scales, int m_rows,
                                const std::uint8_t* q_packed, const std::uint16_t* w_scale_f16,
                                int N, int K, float* y_out) {
    if (!ready_ || !impl_ || m_rows <= 0) return false;
    const int sid = static_cast<int>(shape);
    if (sid < 0 || sid >= 4) return false;
    const auto& sp = kSpecs[sid];
    if (K != sp.K || N != sp.N_full) return false;

    std::lock_guard<std::mutex> lk(impl_->exec_mu);
    impl_->prepare_weights(q_packed, w_scale_f16, N, K, sp.N_tile);

    const int num_tiles = N / sp.N_tile;
    const float sc_out = sp.out_range / 127.0f;
    uint32_t da[2] = {static_cast<uint32_t>(kTileM), static_cast<uint32_t>(K)};
    uint32_t db[2] = {static_cast<uint32_t>(K), static_cast<uint32_t>(sp.N_tile)};
    uint32_t dc[2] = {static_cast<uint32_t>(kTileM), static_cast<uint32_t>(sp.N_tile)};

    Qnn_Tensor_t ins[2] = {
        make_u8_tensor("in_a", QNN_TENSOR_TYPE_APP_WRITE, da, 1.0f / 127.0f, -128, impl_->tensor_ids[sid][0]),
        make_u8_tensor("in_b", QNN_TENSOR_TYPE_APP_WRITE, db, 1.0f / 127.0f, -128, impl_->tensor_ids[sid][1]),
    };
    Qnn_Tensor_t outs[1] = {
        make_u8_tensor("out_c", QNN_TENSOR_TYPE_APP_READ, dc, sc_out, -128, impl_->tensor_ids[sid][2]),
    };

    const uint32_t a_bytes = static_cast<uint32_t>(static_cast<std::size_t>(kTileM) * K);
    const uint32_t b_bytes = static_cast<uint32_t>(static_cast<std::size_t>(K) * sp.N_tile);
    const uint32_t c_bytes = static_cast<uint32_t>(static_cast<std::size_t>(kTileM) * sp.N_tile);
    outs[0].v1.clientBuf = {impl_->scratch_c_u8.data(), c_bytes};
    std::vector<uint8_t> pad_a;

    for (int mt = 0; mt < m_rows; mt += kTileM) {
        const int cur_m = std::min(kTileM, m_rows - mt);
        if (cur_m == kTileM) {
            ins[0].v1.clientBuf = {const_cast<uint8_t*>(a_u8 + static_cast<std::size_t>(mt) * K), a_bytes};
        } else {
            pad_a.assign(a_bytes, 128);
            std::memcpy(pad_a.data(), a_u8 + static_cast<std::size_t>(mt) * K, static_cast<std::size_t>(cur_m) * K);
            ins[0].v1.clientBuf = {pad_a.data(), a_bytes};
        }
        for (int nt = 0; nt < num_tiles; ++nt) {
            ins[1].v1.clientBuf = {impl_->cached_b_tiles[nt].data(), b_bytes};
            if (impl_->api.graphExecute(impl_->graphs[sid], ins, 2, outs, 1, nullptr, nullptr) != QNN_SUCCESS) {
                return false;
            }
            const int n_off = nt * sp.N_tile;
            const uint8_t* c_ptr = impl_->scratch_c_u8.data();
            const float* bs = impl_->cached_b_scales.data() + n_off;
            for (int m = 0; m < cur_m; ++m) {
                const float sa = a_scales[mt + m] * sc_out;
                const uint8_t* cr = c_ptr + static_cast<std::size_t>(m) * sp.N_tile;
                float* yr = y_out + static_cast<std::size_t>(mt + m) * N + n_off;
                int nl = 0;
#if defined(__aarch64__)
                const float32x4_t vsa = vdupq_n_f32(sa);
                const int32x4_t v128 = vdupq_n_s32(128);
                for (; nl + 8 <= sp.N_tile; nl += 8) {
                    uint8x8_t c8 = vld1_u8(cr + nl);
                    uint16x8_t c16 = vmovl_u8(c8);
                    int32x4_t lo = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_low_u16(c16))), v128);
                    int32x4_t hi = vsubq_s32(vreinterpretq_s32_u32(vmovl_u16(vget_high_u16(c16))), v128);
                    vst1q_f32(yr + nl,     vmulq_f32(vmulq_f32(vcvtq_f32_s32(lo), vsa), vld1q_f32(bs + nl)));
                    vst1q_f32(yr + nl + 4, vmulq_f32(vmulq_f32(vcvtq_f32_s32(hi), vsa), vld1q_f32(bs + nl + 4)));
                }
#endif
                for (; nl < sp.N_tile; ++nl) {
                    yr[nl] = static_cast<float>(static_cast<int>(cr[nl]) - 128) * sa * bs[nl];
                }
            }
        }
    }
    return true;
}

#else

struct QnnHtpRuntime::Impl {};

QnnHtpRuntime::QnnHtpRuntime() {
    info_ = "Built without PIH3_HAS_QNN (r_npu=0 fallback)";
}

QnnHtpRuntime::~QnnHtpRuntime() = default;

void QnnHtpRuntime::prewarm_weights(LinearShapeId, const std::uint8_t*, const std::uint16_t*, int, int) {}

bool QnnHtpRuntime::run_u8_rows(LinearShapeId, const std::uint8_t*, const float*, int,
                                const std::uint8_t*, const std::uint16_t*, int, int, float*) {
    return false;
}

#endif

QnnHtpRuntime& QnnHtpRuntime::global() {
    static QnnHtpRuntime rt;
    return rt;
}

} // namespace pih3
