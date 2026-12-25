#include "pih3/dwd_decoder.h"
#include "pih3/dtypes.h"
#include "pih3/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <sys/stat.h>
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace pih3 {
namespace {

inline float read_val(const TensorView* tv, std::size_t idx) noexcept {
    if (!tv) return 0.0f;
    if (tv->dtype == Dtype::F16) return fp16_to_f32(reinterpret_cast<const fp16_t*>(tv->data)[idx]);
    if (tv->dtype == Dtype::BF16) return bf16_to_f32(reinterpret_cast<const bf16_t*>(tv->data)[idx]);
    if (tv->dtype == Dtype::F32) return reinterpret_cast<const float*>(tv->data)[idx];
    return 0.0f;
}

inline float dot_f32_f16_dwd(const float* a, const fp16_t* b, int K) noexcept {
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    const __fp16* bp = reinterpret_cast<const __fp16*>(b);
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        float16x8_t bv = vld1q_f16(bp + k);
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + k), vcvt_f32_f16(vget_low_f16(bv)));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + k + 4), vcvt_f32_f16(vget_high_f16(bv)));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; k < K; ++k) sum += a[k] * static_cast<float>(bp[k]);
    return sum;
#else
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) sum += a[k] * fp16_to_f32(b[k]);
    return sum;
#endif
}

inline float dot_f32_bf16_dwd(const float* a, const bf16_t* b, int K) noexcept {
#if defined(__aarch64__) || defined(_M_ARM64)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int k = 0;
    for (; k + 8 <= K; k += 8) {
        uint16x8_t bv = vld1q_u16(b + k);
        uint32x4_t lo = vshlq_n_u32(vmovl_u16(vget_low_u16(bv)), 16);
        uint32x4_t hi = vshlq_n_u32(vmovl_u16(vget_high_u16(bv)), 16);
        acc0 = vfmaq_f32(acc0, vld1q_f32(a + k), vreinterpretq_f32_u32(lo));
        acc1 = vfmaq_f32(acc1, vld1q_f32(a + k + 4), vreinterpretq_f32_u32(hi));
    }
    float sum = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; k < K; ++k) sum += a[k] * bf16_to_f32(b[k]);
    return sum;
#else
    float sum = 0.0f;
    for (int k = 0; k < K; ++k) sum += a[k] * bf16_to_f32(b[k]);
    return sum;
#endif
}

bool write_ppm(const std::string& path, const std::uint8_t* rgb, int w, int h) {
    FILE* fp = std::fopen(path.c_str(), "wb");
    if (!fp) return false;
    std::fprintf(fp, "P6\n%d %d\n255\n", w, h);
    const std::size_t n = static_cast<std::size_t>(w) * h * 3;
    const bool ok = (std::fwrite(rgb, 1, n, fp) == n);
    std::fclose(fp);
    return ok;
}

} // namespace

const TensorView* SolH3DwdDecoder::find_opt(const std::string& name) const {
    if (tgpu_) {
        if (const TensorView* tv = tgpu_->find(name)) return tv;
        return tgpu_->find("model.diffusion_model." + name);
    }
    if (!st_) return nullptr;
    if (st_->has(name)) return &st_->at(name);
    std::string alt = "model.diffusion_model." + name;
    return st_->has(alt) ? &st_->at(alt) : nullptr;
}

SolH3DwdDecoder::SolH3DwdDecoder(const std::string& model_or_dwd_path) {
    const bool is_asft_ext = (model_or_dwd_path.size() >= 5 &&
        (model_or_dwd_path.compare(model_or_dwd_path.size() - 5, 5, ".asft") == 0 ||
         model_or_dwd_path.compare(model_or_dwd_path.size() - 5, 5, ".tgpu") == 0));
    if (is_asft_ext) {
        tgpu_ = std::make_unique<TgpuFile>(model_or_dwd_path);
    } else {
        st_ = std::make_unique<SafetensorsFile>(model_or_dwd_path);
    }
    valid_ = (find_opt("dwd_pixel_refiner.blocks.0.attn.to_qkv.weight") != nullptr);
}

void SolH3DwdDecoder::linear_fp16_or_bf16(const float* x, int M, int K,
                                          const TensorView* w, const TensorView* b, float* y) const {
    if (!w || w->shape.size() != 2) return;
    const int N = static_cast<int>(w->shape[0]);
    std::vector<float> bias_f32(static_cast<std::size_t>(N), 0.0f);
    if (b) {
        for (int n = 0; n < N; ++n) bias_f32[n] = read_val(b, static_cast<std::size_t>(n));
    }
    // 4-row tiled parallel over N (4x less DRAM traffic for FP16 weights!)
    ThreadPool::global().parallel_for(N, [&](int, int n0, int n1) {
        if (w->dtype == Dtype::F16) {
            const auto* wp = reinterpret_cast<const fp16_t*>(w->data);
            for (int m = 0; m < M; m += 4) {
                const int mb = std::min(4, M - m);
                const float* x0 = x + static_cast<std::size_t>(m) * K;
                const float* x1 = (mb > 1) ? x0 + K : x0;
                const float* x2 = (mb > 2) ? x1 + K : x0;
                const float* x3 = (mb > 3) ? x2 + K : x0;
                for (int n = n0; n < n1; ++n) {
                    const float bv = bias_f32[n];
                    const fp16_t* wr = wp + static_cast<std::size_t>(n) * K;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    if (mb == 4) {
                        const __fp16* bp = reinterpret_cast<const __fp16*>(wr);
                        float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                        float32x4_t a2 = vdupq_n_f32(0.0f), a3 = vdupq_n_f32(0.0f);
                        int k = 0;
                        for (; k + 8 <= K; k += 8) {
                            float16x8_t wv = vld1q_f16(bp + k);
                            float32x4_t wl = vcvt_f32_f16(vget_low_f16(wv));
                            float32x4_t wh = vcvt_f32_f16(vget_high_f16(wv));
                            a0 = vfmaq_f32(a0, vld1q_f32(x0 + k), wl); a0 = vfmaq_f32(a0, vld1q_f32(x0 + k + 4), wh);
                            a1 = vfmaq_f32(a1, vld1q_f32(x1 + k), wl); a1 = vfmaq_f32(a1, vld1q_f32(x1 + k + 4), wh);
                            a2 = vfmaq_f32(a2, vld1q_f32(x2 + k), wl); a2 = vfmaq_f32(a2, vld1q_f32(x2 + k + 4), wh);
                            a3 = vfmaq_f32(a3, vld1q_f32(x3 + k), wl); a3 = vfmaq_f32(a3, vld1q_f32(x3 + k + 4), wh);
                        }
                        float s0 = vaddvq_f32(a0), s1 = vaddvq_f32(a1), s2 = vaddvq_f32(a2), s3 = vaddvq_f32(a3);
                        for (; k < K; ++k) {
                            const float wf = static_cast<float>(bp[k]);
                            s0 += x0[k] * wf; s1 += x1[k] * wf; s2 += x2[k] * wf; s3 += x3[k] * wf;
                        }
                        y[static_cast<std::size_t>(m + 0) * N + n] = bv + s0;
                        y[static_cast<std::size_t>(m + 1) * N + n] = bv + s1;
                        y[static_cast<std::size_t>(m + 2) * N + n] = bv + s2;
                        y[static_cast<std::size_t>(m + 3) * N + n] = bv + s3;
                        continue;
                    }
#endif
                    for (int i = 0; i < mb; ++i)
                        y[static_cast<std::size_t>(m + i) * N + n] = bv + dot_f32_f16_dwd(x + static_cast<std::size_t>(m + i) * K, wr, K);
                }
            }
        } else if (w->dtype == Dtype::BF16) {
            const auto* wp = reinterpret_cast<const bf16_t*>(w->data);
            for (int m = 0; m < M; ++m) {
                const float* xr = x + static_cast<std::size_t>(m) * K;
                for (int n = n0; n < n1; ++n)
                    y[static_cast<std::size_t>(m) * N + n] = bias_f32[n] + dot_f32_bf16_dwd(xr, wp + static_cast<std::size_t>(n) * K, K);
            }
        } else {
            const auto* wp = reinterpret_cast<const float*>(w->data);
            for (int m = 0; m < M; ++m) {
                const float* xr = x + static_cast<std::size_t>(m) * K;
                for (int n = n0; n < n1; ++n) {
                    const float* wr = wp + static_cast<std::size_t>(n) * K;
                    float acc = bias_f32[n];
                    for (int k = 0; k < K; ++k) acc += xr[k] * wr[k];
                    y[static_cast<std::size_t>(m) * N + n] = acc;
                }
            }
        }
    });
}

int SolH3DwdDecoder::decode_to_ppm(const std::vector<float>& video_features,
                                   int t_lat, int h_tok, int w_tok,
                                   const float* final_t_emb,
                                   const std::string& out_dir) const {
    if (!valid_ || t_lat <= 0 || h_tok <= 0 || w_tok <= 0) return 0;
    ::mkdir(out_dir.c_str(), 0755);

    constexpr int kHidden = 5376;
    constexpr int kSolDim = 2048;
    constexpr int kSolHeads = 32;
    constexpr int kSolHeadDim = 64;
    constexpr int kRopePairs = 24;
    constexpr int kSolBlock = 5;
    constexpr int kSolWindow = 16;
    constexpr int kTimeShift = 2;
    constexpr int kGlobal = 5;
    constexpr float kTwoPi = 6.2831853071795864769f;
    static constexpr float kRgbMean[3] = {-0.03f, -0.088f, -0.188f};
    static constexpr float kRgbStd[3] = {0.458f, 0.448f, 0.450f};
    static constexpr float kRopeInvFreq[8] = {
        1.0f, 0.5623413251903491f, 0.31622776601683794f, 0.17782794100389228f,
        0.1f, 0.05623413251903491f, 0.031622776601683794f, 0.01778279410038923f,
    };

    const int h_lat = h_tok * 2;
    const int w_lat = w_tok * 2;
    const int width = w_lat * 16;
    const int height = h_lat * 16;
    const int hw = h_lat * w_lat;
    const int tok_per_lat = h_tok * w_tok;

    const TensorView* dwd_norm_w = find_opt("dwd_norm_out.linear.weight");
    const TensorView* dwd_norm_b = find_opt("dwd_norm_out.linear.bias");
    const TensorView* feat_exp_w = find_opt("dwd_pixel_refiner.feature_expand.weight");
    const TensorView* feat_exp_b = find_opt("dwd_pixel_refiner.feature_expand.bias");
    const TensorView* reg_tok = find_opt("dwd_pixel_refiner.register_tokens");
    const TensorView* norm_out_w = find_opt("dwd_pixel_refiner.norm_out.weight");
    const TensorView* norm_out_b = find_opt("dwd_pixel_refiner.norm_out.bias");
    const TensorView* first_out_w = find_opt("dwd_pixel_refiner.first_frame_proj_out.weight");
    const TensorView* first_out_b = find_opt("dwd_pixel_refiner.first_frame_proj_out.bias");
    const TensorView* rest_out_w = find_opt("dwd_pixel_refiner.proj_out.weight");
    const TensorView* rest_out_b = find_opt("dwd_pixel_refiner.proj_out.bias");
    if (!feat_exp_w || !first_out_w || !rest_out_w) return 0;

    // 0. Exact Tela dwd_norm_out (dwd_kernels.cu:28): SiLU(t_emb) -> [scale, shift] -> AdaLayerNorm
    std::vector<float> dwd_scale(kHidden, 0.0f), dwd_shift(kHidden, 0.0f);
    if (dwd_norm_w && final_t_emb) {
        double silu_t[8];
        for (int k = 0; k < 8; ++k) {
            const double tk = static_cast<double>(final_t_emb[k]);
            silu_t[k] = tk / (1.0 + std::exp(-tk));
        }
        for (int c = 0; c < kHidden; ++c) {
            double sc = dwd_norm_b ? static_cast<double>(read_val(dwd_norm_b, static_cast<std::size_t>(c))) : 0.0;
            double sh = dwd_norm_b ? static_cast<double>(read_val(dwd_norm_b, static_cast<std::size_t>(kHidden + c))) : 0.0;
            for (int k = 0; k < 8; ++k) {
                sc += silu_t[k] * static_cast<double>(read_val(dwd_norm_w, static_cast<std::size_t>(c) * 8 + k));
                sh += silu_t[k] * static_cast<double>(read_val(dwd_norm_w, static_cast<std::size_t>(kHidden + c) * 8 + k));
            }
            dwd_scale[c] = static_cast<float>(sc);
            dwd_shift[c] = static_cast<float>(sh);
        }
    }

    // Build full block-grouped token tensor x across all blocks (exact Tela DwdGeometry: nb blocks of <=5 latents + 5 global)
    const int nb = (t_lat + kSolBlock - 1) / kSolBlock;
    std::vector<int> row_start(nb + 1, 0);
    for (int b = 0; b <= nb; ++b) {
        row_start[b] = std::min(b * kSolBlock, t_lat) * hw + b * kGlobal;
    }
    const int total_rows = row_start[nb];
    std::vector<float> x(static_cast<std::size_t>(total_rows) * kSolDim, 0.0f);

    // 1. AdaLayerNorm(video_features) -> feature_expand -> permute + 4 register tokens + 1 zero token per block
    for (int b = 0; b < nb; ++b) {
        const int t0 = b * kSolBlock;
        const int n_b = std::min(kSolBlock, t_lat - t0);
        const int in_rows = n_b * tok_per_lat;
        std::vector<float> normed_h(static_cast<std::size_t>(in_rows) * kHidden);
        const float* src_base = video_features.data() + static_cast<std::size_t>(t0) * tok_per_lat * kHidden;
        ThreadPool::global().parallel_for(in_rows, [&](int, int r0, int r1) {
            for (int r = r0; r < r1; ++r) {
                const float* sr = src_base + static_cast<std::size_t>(r) * kHidden;
                float* dr = normed_h.data() + static_cast<std::size_t>(r) * kHidden;
                double sum = 0.0;
                for (int d = 0; d < kHidden; ++d) sum += sr[d];
                const float mean = static_cast<float>(sum / kHidden);
                double var = 0.0;
                for (int d = 0; d < kHidden; ++d) {
                    const float diff = sr[d] - mean;
                    var += static_cast<double>(diff) * diff;
                }
                const float inv = 1.0f / std::sqrt(static_cast<float>(var / kHidden) + 1e-6f);
                for (int d = 0; d < kHidden; ++d) {
                    dr[d] = ((sr[d] - mean) * inv) * (1.0f + dwd_scale[d]) + dwd_shift[d];
                }
            }
        });

        std::vector<float> expanded(static_cast<std::size_t>(in_rows) * 4 * kSolDim);
        linear_fp16_or_bf16(normed_h.data(), in_rows, kHidden, feat_exp_w, feat_exp_b, expanded.data());

        const int br0 = row_start[b];
        for (int i = 0; i < in_rows; ++i) {
            const int lt = i / tok_per_lat;
            const int rem = i % tok_per_lat;
            const int hy = rem / w_tok;
            const int wx = rem % w_tok;
            for (int ry = 0; ry < 2; ++ry) {
                for (int rx = 0; rx < 2; ++rx) {
                    const int dst_row = br0 + (lt * h_lat + hy * 2 + ry) * w_lat + (wx * 2 + rx);
                    std::memcpy(x.data() + static_cast<std::size_t>(dst_row) * kSolDim,
                                expanded.data() + (static_cast<std::size_t>(i) * 4 + ry * 2 + rx) * kSolDim,
                                kSolDim * sizeof(float));
                }
            }
        }
        const int g_row = row_start[b + 1] - kGlobal;
        if (reg_tok && reg_tok->numel() >= 4 * kSolDim) {
            for (int i = 0; i < 4 * kSolDim; ++i) {
                x[static_cast<std::size_t>(g_row) * kSolDim + i] = read_val(reg_tok, static_cast<std::size_t>(i));
            }
        }
    }

    auto row_of = [&](int t, int y, int px) -> int {
        const int b = t / kSolBlock;
        return row_start[b] + (t - b * kSolBlock) * hw + y * w_lat + px;
    };
    auto axis_spans = [](int n, int shift, int size) {
        std::vector<std::pair<int, int>> out;
        const int cnt = (n + shift + size - 1) / size;
        for (int i = 0; i < cnt; ++i) {
            const int lo = std::max(i * size - shift, 0);
            const int hi = std::min((i + 1) * size - shift, n);
            if (hi > lo) out.emplace_back(lo, hi);
        }
        return out;
    };

    // 2. 8 SolH3 pixel refiner blocks (exact Tela dwd_head.cpp: RMSNorm + 3D RoPE + shifted 5x16x16 window + SwiGLU)
    // Chunked linears keep scratch < 40 MB even at 1376x768 5s (136k rows)!
    constexpr int kRowChunk = 256;
    std::vector<float> norm_chunk(static_cast<std::size_t>(kRowChunk) * kSolDim);
    std::vector<float> qkv_chunk(static_cast<std::size_t>(kRowChunk) * 3 * kSolDim);
    std::vector<float> o_chunk(static_cast<std::size_t>(kRowChunk) * kSolDim);
    std::vector<float> Q(static_cast<std::size_t>(total_rows) * kSolDim);
    std::vector<float> K(static_cast<std::size_t>(total_rows) * kSolDim);
    std::vector<float> V(static_cast<std::size_t>(total_rows) * kSolDim);
    std::vector<float> attn_out(x.size());
    std::vector<float> ff1_raw(static_cast<std::size_t>(kRowChunk) * 16384);
    std::vector<float> ff1(static_cast<std::size_t>(kRowChunk) * 8192);
    std::vector<float> ff2(static_cast<std::size_t>(kRowChunk) * kSolDim);

    for (int blk = 0; blk < 8; ++blk) {
        std::string bp = "dwd_pixel_refiner.blocks." + std::to_string(blk);
        const TensorView* n1 = find_opt(bp + ".norm1.weight");
        const TensorView* n2 = find_opt(bp + ".norm2.weight");
        const TensorView* s1 = find_opt(bp + ".scale1");
        const TensorView* s2 = find_opt(bp + ".scale2");
        const TensorView* w_qkv = find_opt(bp + ".attn.to_qkv.weight");
        const TensorView* b_qkv = find_opt(bp + ".attn.to_qkv.bias");
        const TensorView* w_out = find_opt(bp + ".attn.to_out.weight");
        const TensorView* b_out = find_opt(bp + ".attn.to_out.bias");
        const TensorView* w1 = find_opt(bp + ".ff.w1.weight");
        const TensorView* b1 = find_opt(bp + ".ff.w1.bias");
        const TensorView* w2 = find_opt(bp + ".ff.w2.weight");
        const TensorView* b2 = find_opt(bp + ".ff.w2.bias");
        if (!w_qkv || !w_out || !w1 || !w2) break;

        std::vector<float> n1_w(kSolDim, 1.0f), n2_w(kSolDim, 1.0f), s1_w(kSolDim, 1.0f), s2_w(kSolDim, 1.0f);
        for (int d = 0; d < kSolDim; ++d) {
            if (n1) n1_w[d] = read_val(n1, d);
            if (n2) n2_w[d] = read_val(n2, d);
            if (s1) s1_w[d] = read_val(s1, d);
            if (s2) s2_w[d] = read_val(s2, d);
        }

        // Chunked Norm1 (RMSNorm) + QKV + interleaved split + per-head RMSNorm + 24-pair 3D RoPE
        const int shift_s = (blk & 1) ? (kSolWindow / 2) : 0;
        const int shift_t = (blk & 1) ? kTimeShift : 0;
        for (int b = 0; b < nb; ++b) {
            const int br0 = row_start[b];
            const int len_b = row_start[b + 1] - br0;
            const int tok_rows = len_b - kGlobal;
            const int t0 = b * kSolBlock;
            for (int l_off = 0; l_off < len_b; l_off += kRowChunk) {
                const int len = std::min(kRowChunk, len_b - l_off);
                ThreadPool::global().parallel_for(len, [&](int, int r0, int r1) {
                    for (int r = r0; r < r1; ++r) {
                        const float* src = x.data() + static_cast<std::size_t>(br0 + l_off + r) * kSolDim;
                        float* dst = norm_chunk.data() + static_cast<std::size_t>(r) * kSolDim;
                        float ss = 0.0f;
                        for (int d = 0; d < kSolDim; ++d) ss += src[d] * src[d];
                        const float inv = 1.0f / std::sqrt(ss / kSolDim + 1e-6f);
                        for (int d = 0; d < kSolDim; ++d) dst[d] = src[d] * inv * n1_w[d];
                    }
                });
                linear_fp16_or_bf16(norm_chunk.data(), len, kSolDim, w_qkv, b_qkv, qkv_chunk.data());
                ThreadPool::global().parallel_for(len, [&](int, int r0, int r1) {
                    float cs_c[kRopePairs], cs_s[kRopePairs];
                    for (int r = r0; r < r1; ++r) {
                        const int lr = l_off + r;
                        const int row = br0 + lr;
                        if (lr >= tok_rows) {
                            for (int p = 0; p < kRopePairs; ++p) { cs_c[p] = 1.0f; cs_s[p] = 0.0f; }
                        } else {
                            const int px = lr % w_lat, rem = lr / w_lat, py = rem % h_lat, pt = t0 + rem / h_lat;
                            const float ct = (static_cast<float>((pt + shift_t) % kSolBlock) + 0.5f) / kSolBlock * 2.0f - 1.0f;
                            const float cy = (static_cast<float>((py + shift_s) % kSolWindow) + 0.5f) / kSolWindow * 2.0f - 1.0f;
                            const float cx = (static_cast<float>((px + shift_s) % kSolWindow) + 0.5f) / kSolWindow * 2.0f - 1.0f;
                            for (int k = 0; k < 8; ++k) {
                                const float at = kTwoPi * ct * kRopeInvFreq[k];
                                const float ay = kTwoPi * cy * kRopeInvFreq[k];
                                const float ax = kTwoPi * cx * kRopeInvFreq[k];
                                cs_c[k] = std::cos(at); cs_s[k] = std::sin(at);
                                cs_c[8 + k] = std::cos(ay); cs_s[8 + k] = std::sin(ay);
                                cs_c[16 + k] = std::cos(ax); cs_s[16 + k] = std::sin(ax);
                            }
                        }
                        const float* qkv_row = qkv_chunk.data() + static_cast<std::size_t>(r) * (3 * kSolDim);
                        for (int h = 0; h < kSolHeads; ++h) {
                            const float* base = qkv_row + h * (3 * kSolHeadDim);
                            float* qd = Q.data() + static_cast<std::size_t>(row) * kSolDim + h * kSolHeadDim;
                            float* kd = K.data() + static_cast<std::size_t>(row) * kSolDim + h * kSolHeadDim;
                            float* vd = V.data() + static_cast<std::size_t>(row) * kSolDim + h * kSolHeadDim;
                            std::memcpy(vd, base + 2 * kSolHeadDim, kSolHeadDim * sizeof(float));

                            auto norm_rope = [&](const float* src, float* dst) {
                                float ss = 0.0f;
                                for (int d = 0; d < kSolHeadDim; ++d) ss += src[d] * src[d];
                                const float inv = 1.0f / std::sqrt(ss / kSolHeadDim + 1e-6f);
                                float tmp[kSolHeadDim];
                                for (int d = 0; d < kSolHeadDim; ++d) tmp[d] = src[d] * inv;
                                for (int p = 0; p < kRopePairs; ++p) {
                                    dst[p] = tmp[p] * cs_c[p] - tmp[p + kRopePairs] * cs_s[p];
                                    dst[p + kRopePairs] = tmp[p] * cs_s[p] + tmp[p + kRopePairs] * cs_c[p];
                                }
                                for (int d = 2 * kRopePairs; d < kSolHeadDim; ++d) dst[d] = tmp[d];
                            };
                            norm_rope(base, qd);
                            norm_rope(base + kSolHeadDim, kd);
                        }
                    }
                });
            }
        }

        // Exact shifted 5x16x16 windowed attention + global tokens (dwd_head.cpp:89-120)
        std::fill(attn_out.begin(), attn_out.end(), 0.0f);
        const float inv_s = 1.0f / std::sqrt(static_cast<float>(kSolHeadDim));
        auto attend_window = [&](const std::vector<int>& q_idx, const std::vector<int>& k_idx) {
            const int nq = static_cast<int>(q_idx.size());
            const int nkv = static_cast<int>(k_idx.size());
            ThreadPool::global().parallel_for(kSolHeads, [&](int, int h0, int h1) {
                std::vector<float> scores(static_cast<std::size_t>(nkv));
                for (int h = h0; h < h1; ++h) {
                    const int hoff = h * kSolHeadDim;
                    for (int i = 0; i < nq; ++i) {
                        const float* qr = Q.data() + static_cast<std::size_t>(q_idx[i]) * kSolDim + hoff;
                        float mx = -1e30f;
                        for (int j = 0; j < nkv; ++j) {
                            const float* kr = K.data() + static_cast<std::size_t>(k_idx[j]) * kSolDim + hoff;
#if defined(__aarch64__) || defined(_M_ARM64)
                            float32x4_t a0 = vdupq_n_f32(0.0f), a1 = vdupq_n_f32(0.0f);
                            for (int d = 0; d < kSolHeadDim; d += 8) {
                                a0 = vfmaq_f32(a0, vld1q_f32(qr + d), vld1q_f32(kr + d));
                                a1 = vfmaq_f32(a1, vld1q_f32(qr + d + 4), vld1q_f32(kr + d + 4));
                            }
                            const float dot = vaddvq_f32(vaddq_f32(a0, a1));
#else
                            float dot = 0.0f;
                            for (int d = 0; d < kSolHeadDim; ++d) dot += qr[d] * kr[d];
#endif
                            scores[j] = dot * inv_s;
                            if (scores[j] > mx) mx = scores[j];
                        }
                        float sum = 0.0f;
                        for (int j = 0; j < nkv; ++j) { scores[j] = std::exp(scores[j] - mx); sum += scores[j]; }
                        const float inv_sum = 1.0f / std::max(1e-12f, sum);
                        float* od = attn_out.data() + static_cast<std::size_t>(q_idx[i]) * kSolDim + hoff;
                        for (int j = 0; j < nkv; ++j) {
                            const float p = scores[j] * inv_sum;
                            const float* vr = V.data() + static_cast<std::size_t>(k_idx[j]) * kSolDim + hoff;
#if defined(__aarch64__) || defined(_M_ARM64)
                            float32x4_t pv = vdupq_n_f32(p);
                            for (int d = 0; d < kSolHeadDim; d += 8) {
                                vst1q_f32(od + d, vfmaq_f32(vld1q_f32(od + d), pv, vld1q_f32(vr + d)));
                                vst1q_f32(od + d + 4, vfmaq_f32(vld1q_f32(od + d + 4), pv, vld1q_f32(vr + d + 4)));
                            }
#else
                            for (int d = 0; d < kSolHeadDim; ++d) od[d] += p * vr[d];
#endif
                        }
                    }
                }
            });
        };

        for (auto [t_lo, t_hi] : axis_spans(t_lat, shift_t, kSolBlock)) {
            const int b0 = t_lo / kSolBlock;
            const int b1 = (t_hi - 1) / kSolBlock;
            std::vector<int> gk;
            for (int b = b0; b <= b1; ++b)
                for (int s = 0; s < kGlobal; ++s) gk.push_back(row_start[b + 1] - kGlobal + s);
            for (auto [y_lo, y_hi] : axis_spans(h_lat, shift_s, kSolWindow)) {
                for (auto [x_lo, x_hi] : axis_spans(w_lat, shift_s, kSolWindow)) {
                    std::vector<int> q_idx;
                    for (int t = t_lo; t < t_hi; ++t)
                        for (int y = y_lo; y < y_hi; ++y)
                            for (int px = x_lo; px < x_hi; ++px)
                                q_idx.push_back(row_of(t, y, px));
                    std::vector<int> k_idx = q_idx;
                    k_idx.insert(k_idx.end(), gk.begin(), gk.end());
                    attend_window(q_idx, k_idx);
                }
            }
        }
        // Global tokens attend to their own block (all local + global tokens)
        for (int b = 0; b < nb; ++b) {
            std::vector<int> g_q, b_k;
            for (int r = row_start[b]; r < row_start[b + 1]; ++r) b_k.push_back(r);
            for (int s = 0; s < kGlobal; ++s) g_q.push_back(row_start[b + 1] - kGlobal + s);
            attend_window(g_q, b_k);
        }

        // Chunked OutProj + Gated Residual
        for (int off = 0; off < total_rows; off += kRowChunk) {
            const int len = std::min(kRowChunk, total_rows - off);
            linear_fp16_or_bf16(attn_out.data() + static_cast<std::size_t>(off) * kSolDim, len, kSolDim, w_out, b_out, o_chunk.data());
            for (int r = 0; r < len; ++r) {
                float* xr = x.data() + static_cast<std::size_t>(off + r) * kSolDim;
                const float* orow = o_chunk.data() + static_cast<std::size_t>(r) * kSolDim;
                for (int d = 0; d < kSolDim; ++d) xr[d] += orow[d] * s1_w[d];
            }
        }

        // Chunked Norm2 (RMSNorm) + SwiGLU FFN (keeps scratch < 40 MB even at 1376x768 5s!)
        for (int off = 0; off < total_rows; off += kRowChunk) {
            const int len = std::min(kRowChunk, total_rows - off);
            ThreadPool::global().parallel_for(len, [&](int, int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const float* src = x.data() + static_cast<std::size_t>(off + r) * kSolDim;
                    float* dst = norm_chunk.data() + static_cast<std::size_t>(r) * kSolDim;
                    float ss = 0.0f;
                    for (int d = 0; d < kSolDim; ++d) ss += src[d] * src[d];
                    const float inv = 1.0f / std::sqrt(ss / kSolDim + 1e-6f);
                    for (int d = 0; d < kSolDim; ++d) dst[d] = src[d] * inv * n2_w[d];
                }
            });
            linear_fp16_or_bf16(norm_chunk.data(), len, kSolDim, w1, b1, ff1_raw.data());
            ThreadPool::global().parallel_for(len, [&](int, int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const float* sr = ff1_raw.data() + static_cast<std::size_t>(r) * 16384;
                    float* dr = ff1.data() + static_cast<std::size_t>(r) * 8192;
                    for (int d = 0; d < 8192; ++d) {
                        const float g = sr[d];
                        dr[d] = (g / (1.0f + std::exp(-g))) * sr[d + 8192];
                    }
                }
            });
            linear_fp16_or_bf16(ff1.data(), len, 8192, w2, b2, ff2.data());
            for (int r = 0; r < len; ++r) {
                float* xr = x.data() + static_cast<std::size_t>(off + r) * kSolDim;
                const float* fr = ff2.data() + static_cast<std::size_t>(r) * kSolDim;
                for (int d = 0; d < kSolDim; ++d) xr[d] += fr[d] * s2_w[d];
            }
        }
    }

    // 3. Final LayerNorm (`dwd_pixel_refiner.norm_out`) -> first_frame_proj_out / proj_out -> unpatchify_rgb
    std::vector<float> no_w(kSolDim, 1.0f), no_b(kSolDim, 0.0f);
    for (int d = 0; d < kSolDim; ++d) {
        if (norm_out_w) no_w[d] = read_val(norm_out_w, d);
        if (norm_out_b) no_b[d] = read_val(norm_out_b, d);
    }

    int saved_frames = 0;
    std::vector<std::uint8_t> rgb(static_cast<std::size_t>(width) * height * 3);
    for (int b = 0; b < nb; ++b) {
        const int br0 = row_start[b];
        const int tok_rows = row_start[b + 1] - br0 - kGlobal;
        const int n_b = tok_rows / hw;
        std::vector<float> x_no(static_cast<std::size_t>(tok_rows) * kSolDim);
        for (int r = 0; r < tok_rows; ++r) {
            const float* sr = x.data() + static_cast<std::size_t>(br0 + r) * kSolDim;
            float* dr = x_no.data() + static_cast<std::size_t>(r) * kSolDim;
            double sum = 0.0;
            for (int d = 0; d < kSolDim; ++d) sum += sr[d];
            const float mean = static_cast<float>(sum / kSolDim);
            double var = 0.0;
            for (int d = 0; d < kSolDim; ++d) {
                const float diff = sr[d] - mean;
                var += static_cast<double>(diff) * diff;
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(var / kSolDim) + 1e-6f);
            for (int d = 0; d < kSolDim; ++d) dr[d] = (sr[d] - mean) * inv * no_w[d] + no_b[d];
        }

        for (int lt = 0; lt < n_b; ++lt) {
            const bool is_first = (lt == 0);
            const int n_frames = is_first ? 1 : 4;
            const int out_dim = n_frames * 3 * 16 * 16;
            std::vector<float> pix(static_cast<std::size_t>(hw) * out_dim);
            linear_fp16_or_bf16(x_no.data() + static_cast<std::size_t>(lt * hw) * kSolDim,
                                hw, kSolDim, is_first ? first_out_w : rest_out_w,
                                is_first ? first_out_b : rest_out_b, pix.data());

            for (int f = 0; f < n_frames; ++f) {
                for (int hy = 0; hy < h_lat; ++hy) {
                    for (int wx = 0; wx < w_lat; ++wx) {
                        const float* patch = pix.data() + static_cast<std::size_t>(hy * w_lat + wx) * out_dim;
                        for (int py = 0; py < 16; ++py) {
                            for (int px = 0; px < 16; ++px) {
                                const int iy = hy * 16 + py;
                                const int ix = wx * 16 + px;
                                for (int c = 0; c < 3; ++c) {
                                    float v = patch[((c * n_frames + f) * 16 + py) * 16 + px];
                                    v = std::max(-1.0f, std::min(1.0f, v * kRgbStd[c] + kRgbMean[c]));
                                    v = (v * 0.5f + 0.5f) * 255.0f;
                                    rgb[(static_cast<std::size_t>(iy) * width + ix) * 3 + c] =
                                        static_cast<std::uint8_t>(std::max(0.0f, std::min(255.0f, std::rintf(v))));
                                }
                            }
                        }
                    }
                }
                char fname[64];
                std::snprintf(fname, sizeof(fname), "/frame_%04d.ppm", saved_frames++);
                write_ppm(out_dir + fname, rgb.data(), width, height);
            }
        }
    }
    return saved_frames;
}

} // namespace pih3
