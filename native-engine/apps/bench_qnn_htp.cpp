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

#include <dlfcn.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

using GetProvidersFn = Qnn_ErrorHandle_t (*)(const QnnInterface_t***, uint32_t*);

void qnn_log_cb(const char* fmt, QnnLog_Level_t level, uint64_t, va_list args) {
    if (level <= QNN_LOG_LEVEL_ERROR) {
        std::fprintf(stderr, "[QNN-ERR] ");
        std::vfprintf(stderr, fmt, args);
        std::fprintf(stderr, "\n");
    }
}

inline float fp16_to_fp32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x03FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) f = sign;
        else {
            exp = 1;
            while ((mant & 0x0400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x03FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

Qnn_Tensor_t make_quant_tensor(const char* name, Qnn_TensorType_t type,
                               Qnn_DataType_t dtype,
                               uint32_t* dims, uint32_t rank,
                               float scale, int32_t offset) {
    Qnn_Tensor_t t = QNN_TENSOR_INIT;
    t.version = QNN_TENSOR_VERSION_1;
    t.v1.id = 0;
    t.v1.name = name;
    t.v1.type = type;
    t.v1.dataFormat = QNN_TENSOR_DATA_FORMAT_FLAT_BUFFER;
    t.v1.dataType = dtype;
    if (dtype == QNN_DATATYPE_UFIXED_POINT_8 || dtype == QNN_DATATYPE_UFIXED_POINT_16 ||
        dtype == QNN_DATATYPE_SFIXED_POINT_8 || dtype == QNN_DATATYPE_SFIXED_POINT_16) {
        t.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_DEFINED;
        t.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_SCALE_OFFSET;
        t.v1.quantizeParams.scaleOffsetEncoding.scale = scale;
        t.v1.quantizeParams.scaleOffsetEncoding.offset = offset;
    } else {
        t.v1.quantizeParams.encodingDefinition = QNN_DEFINITION_UNDEFINED;
        t.v1.quantizeParams.quantizationEncoding = QNN_QUANTIZATION_ENCODING_UNDEFINED;
    }
    t.v1.rank = rank;
    t.v1.dimensions = dims;
    t.v1.memType = QNN_TENSORMEMTYPE_RAW;
    t.v1.clientBuf.data = nullptr;
    t.v1.clientBuf.dataSize = 0;
    return t;
}

double cosine_sim(const float* a, const float* b, std::size_t n) {
    double dot = 0, na = 0, nb = 0;
    for (std::size_t i = 0; i < n; ++i) {
        dot += (double)a[i] * b[i];
        na += (double)a[i] * a[i];
        nb += (double)b[i] * b[i];
    }
    return (na > 0 && nb > 0) ? dot / (std::sqrt(na) * std::sqrt(nb)) : 0.0;
}

// Mirror of TgpuLinearDesc & TgpuHeader from tgpu_format.h for standalone accuracy test
struct TgpuLinearDesc {
    uint32_t N, K, group_size, svd_rank;
    uint64_t q_packed_off, q_packed_bytes;
    uint64_t w_scale_off, w_scale_bytes;
    uint64_t smooth_scale_off, lora_down_off, lora_up_off;
};

struct TgpuHeaderLite {
    uint64_t magic;
    uint32_t version, num_layers, hidden_dim, inner_dim, ffn_dim, flags;
    uint64_t layers_offset, layer_stride, toc_offset;
    uint32_t toc_count, reserved_pad;
    TgpuLinearDesc qkv, out_proj, fc1, fc2;
};

void run_shape_bench(const QNN_INTERFACE_VER_TYPE& api, Qnn_ContextHandle_t ctx,
                     const char* label, int M, int K, int N,
                     Qnn_DataType_t dt_in, Qnn_DataType_t dt_out,
                     float out_range,
                     const uint8_t* real_a = nullptr, const uint8_t* real_b = nullptr,
                     const float* a_scales = nullptr, const float* b_scales = nullptr,
                     const float* y_ref = nullptr, int ref_rows = 0) {
    std::string gname = std::string("mm_") + label;
    Qnn_GraphHandle_t graph = nullptr;
    if (api.graphCreate(ctx, gname.c_str(), nullptr, &graph) != QNN_SUCCESS) {
        std::fprintf(stderr, "  %-22s graphCreate FAILED\n", label);
        return;
    }

    uint32_t dims_a[2] = {(uint32_t)M, (uint32_t)K};
    uint32_t dims_b[2] = {(uint32_t)K, (uint32_t)N};
    uint32_t dims_c[2] = {(uint32_t)M, (uint32_t)N};

    const float sc_in = 1.0f / 127.0f;
    const float sc_out = (dt_out == QNN_DATATYPE_UFIXED_POINT_16) ? (out_range / 32768.0f) : (out_range / 127.0f);
    const int32_t zp_out = (dt_out == QNN_DATATYPE_UFIXED_POINT_16) ? -32768 : -128;

    Qnn_Tensor_t ta = make_quant_tensor("in_a", QNN_TENSOR_TYPE_APP_WRITE, dt_in, dims_a, 2, sc_in, -128);
    Qnn_Tensor_t tb = make_quant_tensor("in_b", QNN_TENSOR_TYPE_APP_WRITE, dt_in, dims_b, 2, sc_in, -128);
    Qnn_Tensor_t tc = make_quant_tensor("out_c", QNN_TENSOR_TYPE_APP_READ, dt_out, dims_c, 2, sc_out, zp_out);

    if (api.tensorCreateGraphTensor(graph, &ta) != QNN_SUCCESS ||
        api.tensorCreateGraphTensor(graph, &tb) != QNN_SUCCESS ||
        api.tensorCreateGraphTensor(graph, &tc) != QNN_SUCCESS) {
        std::fprintf(stderr, "  %-22s tensorCreateGraphTensor FAILED\n", label);
        return;
    }

    Qnn_Tensor_t inputs[2] = {ta, tb};
    Qnn_Tensor_t outputs[1] = {tc};
    Qnn_OpConfig_t op = QNN_OPCONFIG_INIT;
    op.version = QNN_OPCONFIG_VERSION_1;
    op.v1.name = "mm0";
    op.v1.packageName = QNN_OP_PACKAGE_NAME_QTI_AISW;
    op.v1.typeName = QNN_OP_MAT_MUL;
    op.v1.numOfParams = 0;
    op.v1.params = nullptr;
    op.v1.numOfInputs = 2;
    op.v1.inputTensors = inputs;
    op.v1.numOfOutputs = 1;
    op.v1.outputTensors = outputs;

    if (api.graphAddNode(graph, op) != QNN_SUCCESS) {
        std::fprintf(stderr, "  %-22s graphAddNode FAILED\n", label);
        return;
    }

    auto tf0 = std::chrono::steady_clock::now();
    Qnn_ErrorHandle_t frc = api.graphFinalize(graph, nullptr, nullptr);
    double fin_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tf0).count();
    if (frc != QNN_SUCCESS) {
        std::fprintf(stderr, "  %-22s graphFinalize FAILED rc=%lu (%.0f ms)\n", label, (unsigned long)frc, fin_ms);
        return;
    }

    size_t elem_in = (dt_in == QNN_DATATYPE_FLOAT_16) ? 2 : 1;
    size_t elem_out = (dt_out == QNN_DATATYPE_UFIXED_POINT_8) ? 1 : 2;
    std::vector<uint8_t> buf_a, buf_b, buf_c((size_t)M * N * elem_out, 0);
    void* ptr_a = nullptr;
    void* ptr_b = nullptr;
    if (real_a && real_b && elem_in == 1) {
        ptr_a = const_cast<uint8_t*>(real_a);
        ptr_b = const_cast<uint8_t*>(real_b);
    } else {
        buf_a.assign((size_t)M * K * elem_in, 128);
        buf_b.assign((size_t)K * N * elem_in, 128);
        ptr_a = buf_a.data();
        ptr_b = buf_b.data();
    }

    inputs[0].v1.clientBuf = {ptr_a, (uint32_t)((size_t)M * K * elem_in)};
    inputs[1].v1.clientBuf = {ptr_b, (uint32_t)((size_t)K * N * elem_in)};
    outputs[0].v1.clientBuf = {buf_c.data(), (uint32_t)buf_c.size()};

    Qnn_ErrorHandle_t erc = api.graphExecute(graph, inputs, 2, outputs, 1, nullptr, nullptr);
    if (erc != QNN_SUCCESS) {
        std::fprintf(stderr, "  %-22s graphExecute FAILED rc=%lu\n", label, (unsigned long)erc);
        return;
    }

    double best_ms = 1e9;
    for (int it = 0; it < 3; ++it) {
        auto t0 = std::chrono::steady_clock::now();
        api.graphExecute(graph, inputs, 2, outputs, 1, nullptr, nullptr);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        best_ms = std::min(best_ms, ms);
    }

    double gops_work = (2.0 * M * K * N) / 1e9;
    double gops_s = gops_work / (best_ms / 1e3);

    double cos_v = -1.0;
    if (y_ref && ref_rows > 0 && a_scales && b_scales) {
        std::vector<float> y_npu((size_t)ref_rows * N);
        if (dt_out == QNN_DATATYPE_UFIXED_POINT_16) {
            const uint16_t* c16 = reinterpret_cast<const uint16_t*>(buf_c.data());
            for (int m = 0; m < ref_rows; ++m) {
                float sa = a_scales[m];
                for (int n = 0; n < N; ++n) {
                    float c_val = ((int32_t)c16[(size_t)m * N + n] + zp_out) * sc_out;
                    y_npu[(size_t)m * N + n] = c_val * sa * b_scales[n];
                }
            }
        } else if (dt_out == QNN_DATATYPE_FLOAT_16) {
            const uint16_t* c16 = reinterpret_cast<const uint16_t*>(buf_c.data());
            for (int m = 0; m < ref_rows; ++m) {
                float sa = a_scales[m];
                for (int n = 0; n < N; ++n) {
                    y_npu[(size_t)m * N + n] = fp16_to_fp32(c16[(size_t)m * N + n]) * sa * b_scales[n];
                }
            }
        } else if (dt_out == QNN_DATATYPE_UFIXED_POINT_8) {
            const uint8_t* c8 = buf_c.data();
            for (int m = 0; m < ref_rows; ++m) {
                float sa = a_scales[m];
                for (int n = 0; n < N; ++n) {
                    float c_val = ((int32_t)c8[(size_t)m * N + n] + zp_out) * sc_out;
                    y_npu[(size_t)m * N + n] = c_val * sa * b_scales[n];
                }
            }
        }
        cos_v = cosine_sim(y_ref, y_npu.data(), (size_t)ref_rows * N);
    }

    if (cos_v >= 0.0) {
        std::printf("  %-22s [%d,%5d,%5d]: fin=%5.0fms | exec=%6.2fms | %7.1f GOPS (%.2f TOPS) | cos=%.6f\n",
                    label, M, K, N, fin_ms, best_ms, gops_s, gops_s / 1000.0, cos_v);
    } else {
        std::printf("  %-22s [%d,%5d,%5d]: fin=%5.0fms | exec=%6.2fms | %7.1f GOPS (%.2f TOPS)\n",
                    label, M, K, N, fin_ms, best_ms, gops_s, gops_s / 1000.0);
    }
}

} // namespace

int main(int argc, char** argv) {
    const int TileM = (argc >= 2) ? std::atoi(argv[1]) : 512;
    const char* tgpu_path = (argc >= 3) ? argv[2] : "/sdcard/pih3_models/pih3_2step_dwd.tgpu";
    const char* lib_path = "/data/local/tmp/qnn_dsp/libQnnHtp.so";

    void* handle = ::dlopen(lib_path, RTLD_NOW | RTLD_GLOBAL);
    if (!handle) { std::fprintf(stderr, "dlopen failed: %s\n", ::dlerror()); return 1; }
    auto get_providers = reinterpret_cast<GetProvidersFn>(::dlsym(handle, "QnnInterface_getProviders"));
    const QnnInterface_t** providers = nullptr;
    uint32_t num_providers = 0;
    if (!get_providers || get_providers(&providers, &num_providers) != QNN_SUCCESS || num_providers == 0) return 1;
    const auto& api = providers[0]->QNN_INTERFACE_VER_NAME;

    std::printf("=== Hexagon V73 NPU Precision + Real .tgpu Block-0 Accuracy Benchmark (TileM=%d) ===\n", TileM);

    Qnn_LogHandle_t log_h = nullptr;
    api.logCreate(qnn_log_cb, QNN_LOG_LEVEL_ERROR, &log_h);
    Qnn_BackendHandle_t backend = nullptr;
    if (api.backendCreate(log_h, nullptr, &backend) != QNN_SUCCESS) return 2;
    Qnn_DeviceHandle_t device = nullptr;
    api.deviceCreate(log_h, nullptr, &device);

    if (device && api.deviceGetInfrastructure) {
        QnnDevice_Infrastructure_t infra = nullptr;
        if (api.deviceGetInfrastructure(&infra) == QNN_SUCCESS && infra) {
            auto* htp_infra = reinterpret_cast<QnnHtpDevice_Infrastructure_t*>(infra);
            if (htp_infra->infraType == QNN_HTP_DEVICE_INFRASTRUCTURE_TYPE_PERF) {
                uint32_t power_cfg_id = 0;
                if (htp_infra->perfInfra.createPowerConfigId(0, 0, &power_cfg_id) == QNN_SUCCESS) {
                    QnnHtpPerfInfrastructure_PowerConfig_t dcvs = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIG_INIT;
                    dcvs.option = QNN_HTP_PERF_INFRASTRUCTURE_POWER_CONFIGOPTION_DCVS_V3;
                    dcvs.dcvsV3Config.contextId = power_cfg_id;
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
                    htp_infra->perfInfra.setPowerConfig(power_cfg_id, cfgs);
                }
            }
        }
    }

    // Load real Block 0 out_proj from .tgpu and compute FP32 ground truth for 16 rows
    const int K = 7168, N = 5376, REF_ROWS = 16;
    std::vector<uint8_t> real_a((size_t)TileM * K, 128);
    std::vector<uint8_t> real_b((size_t)K * N, 128);
    std::vector<float> a_scales(TileM, 1.0f), b_scales(N, 1.0f);
    std::vector<float> y_ref((size_t)REF_ROWS * N, 0.0f);
    bool have_real = false;

    if (FILE* f = std::fopen(tgpu_path, "rb")) {
        TgpuHeaderLite hdr{};
        if (std::fread(&hdr, sizeof(hdr), 1, f) == 1 && hdr.out_proj.K == (uint32_t)K && hdr.out_proj.N == (uint32_t)N) {
            std::vector<uint8_t> q_packed(hdr.out_proj.q_packed_bytes);
            std::vector<uint16_t> w_scale(hdr.out_proj.w_scale_bytes / 2);
            std::fseek(f, (long)(hdr.layers_offset + hdr.out_proj.q_packed_off), SEEK_SET);
            std::fread(q_packed.data(), 1, q_packed.size(), f);
            std::fseek(f, (long)(hdr.layers_offset + hdr.out_proj.w_scale_off), SEEK_SET);
            std::fread(w_scale.data(), 2, w_scale.size(), f);

            // Time unpacking .tgpu W4 [K/32, N] -> per-column INT8 B[K, N]
            auto tu0 = std::chrono::steady_clock::now();
            const int num_groups = K / 256;
            // Step 1: find per-column max scale across K/256 groups (since max |q| <= 8)
            for (int n = 0; n < N; ++n) {
                float mx = 1e-8f;
                for (int g = 0; g < num_groups; ++g) {
                    float s = std::fabs(fp16_to_fp32(w_scale[(size_t)g * N + n]));
                    if (s > mx) mx = s;
                }
                b_scales[n] = mx * 8.0f; // normalized to [-1, +1] when divided by b_scales[n]
            }
            // Step 2: unpack 4-bit nibbles -> B_u8[k, n] in [1..255], zp=128
            for (int kb = 0; kb < K / 32; ++kb) {
                int g = kb / 8;
                const uint8_t* qp_row = q_packed.data() + (size_t)kb * N * 16;
                const uint16_t* ws_row = w_scale.data() + (size_t)g * N;
                for (int n = 0; n < N; ++n) {
                    float mult = (fp16_to_fp32(ws_row[n]) / b_scales[n]) * 127.0f;
                    const uint8_t* p16 = qp_row + (size_t)n * 16;
                    for (int b = 0; b < 16; ++b) {
                        uint8_t byte = p16[b];
                        int q0 = (int)(byte & 0x0Fu) - 8;
                        int q1 = (int)(byte >> 4) - 8;
                        int v0 = (int)std::lround(q0 * mult) + 128;
                        int v1 = (int)std::lround(q1 * mult) + 128;
                        real_b[(size_t)(kb * 32 + b * 2) * N + n]     = (uint8_t)std::clamp(v0, 1, 255);
                        real_b[(size_t)(kb * 32 + b * 2 + 1) * N + n] = (uint8_t)std::clamp(v1, 1, 255);
                    }
                }
            }
            double unpack_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tu0).count();
            std::printf("Loaded real Block-0 out_proj from %s (1-thread scalar W4->U8 unpack = %.1f ms)\n", tgpu_path, unpack_ms);

            // Generate Gaussian X[TileM, K], quantize per-row to A_u8
            std::mt19937 rng(123);
            std::normal_distribution<float> nd(0.0f, 1.0f);
            std::vector<float> x_fp32((size_t)REF_ROWS * K);
            for (int m = 0; m < TileM; ++m) {
                float mx = 1e-8f;
                std::vector<float> row(K);
                for (int k = 0; k < K; ++k) {
                    float v = nd(rng);
                    row[k] = v;
                    if (m < REF_ROWS) x_fp32[(size_t)m * K + k] = v;
                    float av = std::fabs(v);
                    if (av > mx) mx = av;
                }
                a_scales[m] = mx;
                float inv = 127.0f / mx;
                for (int k = 0; k < K; ++k) {
                    int q = (int)std::lround(row[k] * inv) + 128;
                    real_a[(size_t)m * K + k] = (uint8_t)std::clamp(q, 1, 255);
                }
            }

            // Compute EXACT FP32 reference Y_ref[REF_ROWS, N] directly from .tgpu W4
            for (int kb = 0; kb < K / 32; ++kb) {
                int g = kb / 8;
                const uint8_t* qp_row = q_packed.data() + (size_t)kb * N * 16;
                const uint16_t* ws_row = w_scale.data() + (size_t)g * N;
                for (int n = 0; n < N; ++n) {
                    float ws = fp16_to_fp32(ws_row[n]);
                    const uint8_t* p16 = qp_row + (size_t)n * 16;
                    float w32[32];
                    for (int b = 0; b < 16; ++b) {
                        w32[b * 2]     = ((int)(p16[b] & 0x0Fu) - 8) * ws;
                        w32[b * 2 + 1] = ((int)(p16[b] >> 4) - 8) * ws;
                    }
                    for (int m = 0; m < REF_ROWS; ++m) {
                        const float* xm = x_fp32.data() + (size_t)m * K + kb * 32;
                        float acc = 0.0f;
                        for (int j = 0; j < 32; ++j) acc += xm[j] * w32[j];
                        y_ref[(size_t)m * N + n] += acc;
                    }
                }
            }
            have_real = true;
        }
        std::fclose(f);
    }

    Qnn_ContextHandle_t ctx = nullptr;
    if (api.contextCreate(backend, device, nullptr, &ctx) != QNN_SUCCESS) return 3;

    // 1. Test tuned U8 output ranges + pure FP16 on real out_proj weights!
    run_shape_bench(api, ctx, "out_proj_U8_rng32",   TileM, 7168, 5376,
                    QNN_DATATYPE_UFIXED_POINT_8, QNN_DATATYPE_UFIXED_POINT_8, 32.0f,
                    have_real ? real_a.data() : nullptr, have_real ? real_b.data() : nullptr,
                    a_scales.data(), b_scales.data(), have_real ? y_ref.data() : nullptr, REF_ROWS);
    run_shape_bench(api, ctx, "out_proj_U8_rng16",   TileM, 7168, 5376,
                    QNN_DATATYPE_UFIXED_POINT_8, QNN_DATATYPE_UFIXED_POINT_8, 16.0f,
                    have_real ? real_a.data() : nullptr, have_real ? real_b.data() : nullptr,
                    a_scales.data(), b_scales.data(), have_real ? y_ref.data() : nullptr, REF_ROWS);
    run_shape_bench(api, ctx, "out_proj_F16xF16",    TileM, 7168, 5376,
                    QNN_DATATYPE_FLOAT_16, QNN_DATATYPE_FLOAT_16, 1.0f);

    // 2. Test all N-tiled MiniMax-H3 shapes with fast U8xU8->U8 HMX path!
    run_shape_bench(api, ctx, "qkv_tile_U8",         TileM, 5376, 5376,
                    QNN_DATATYPE_UFIXED_POINT_8, QNN_DATATYPE_UFIXED_POINT_8, 24.0f);
    run_shape_bench(api, ctx, "fc1_tile_U8",         TileM, 5376, 7168,
                    QNN_DATATYPE_UFIXED_POINT_8, QNN_DATATYPE_UFIXED_POINT_8, 24.0f);
    run_shape_bench(api, ctx, "fc2_full_U8",         TileM, 14336, 5376,
                    QNN_DATATYPE_UFIXED_POINT_8, QNN_DATATYPE_UFIXED_POINT_8, 32.0f);

    api.contextFree(ctx, nullptr);
    if (device) api.deviceFree(device);
    api.backendFree(backend);
    if (log_h) api.logFree(log_h);
    ::dlclose(handle);
    return 0;
}
