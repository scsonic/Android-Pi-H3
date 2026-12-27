#include "pih3/spectral_trace.h"
#include "pih3/thread_pool.h"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace pih3 {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr int kLatentC = 24;
constexpr int kPatchDim = 96; // 24 * 2 * 2

// Build orthonormal 1D DCT-II projection matrix P [out_dim, in_dim] = C_out^T * C_in[0:out_dim, :]
// Satisfies P * P^T = I_out (preserves N(0, 1) noise variance!).
std::vector<float> build_dct_shrink_matrix(int out_dim, int in_dim) {
    std::vector<double> c_in(static_cast<std::size_t>(out_dim) * in_dim);
    std::vector<double> c_out(static_cast<std::size_t>(out_dim) * out_dim);

    for (int k = 0; k < out_dim; ++k) {
        const double s_in = std::sqrt((k == 0 ? 1.0 : 2.0) / static_cast<double>(in_dim));
        const double s_out = std::sqrt((k == 0 ? 1.0 : 2.0) / static_cast<double>(out_dim));
        for (int i = 0; i < in_dim; ++i) {
            c_in[static_cast<std::size_t>(k) * in_dim + i] =
                s_in * std::cos(kPi * k * (i + 0.5) / static_cast<double>(in_dim));
        }
        for (int j = 0; j < out_dim; ++j) {
            c_out[static_cast<std::size_t>(k) * out_dim + j] =
                s_out * std::cos(kPi * k * (j + 0.5) / static_cast<double>(out_dim));
        }
    }

    // P[j, i] = sum_{k=0}^{out_dim-1} C_out[k, j] * C_in[k, i]
    std::vector<float> P(static_cast<std::size_t>(out_dim) * in_dim, 0.0f);
    for (int j = 0; j < out_dim; ++j) {
        for (int i = 0; i < in_dim; ++i) {
            double acc = 0.0;
            for (int k = 0; k < out_dim; ++k) {
                acc += c_out[static_cast<std::size_t>(k) * out_dim + j] *
                       c_in[static_cast<std::size_t>(k) * in_dim + i];
            }
            P[static_cast<std::size_t>(j) * in_dim + i] = static_cast<float>(acc);
        }
    }
    return P;
}

} // namespace

float spectral_align_sigma(float sigma, float ratio) noexcept {
    if (sigma <= 0.0f) return 0.0f;
    if (sigma >= 1.0f) return 1.0f;
    const float denom = 1.0f + (ratio - 1.0f) * sigma;
    if (denom <= 1e-6f) return sigma;
    return std::max(0.0f, std::min(1.0f, (sigma * ratio) / denom));
}

std::vector<SpectralStage> plan_spectral_stages(SpectralMode mode, int steps,
                                                int full_h_tok, int full_w_tok,
                                                bool liteca_active) {
    std::vector<SpectralStage> plan(static_cast<std::size_t>(std::max(1, steps)),
                                    SpectralStage{full_h_tok, full_w_tok, 1.0f});
    if (mode == SpectralMode::Off || steps < 2 || full_h_tok < 8 || full_w_tok < 8) {
        return plan;
    }

    const float scale = (mode == SpectralMode::Speed) ? 0.625f : 0.75f;
    int ch = static_cast<int>(std::lround(static_cast<float>(full_h_tok) * scale));
    int cw = static_cast<int>(std::lround(static_cast<float>(full_w_tok) * scale));
    // Keep even token counts and strictly smaller than full resolution
    ch = std::max(4, (ch / 2) * 2);
    cw = std::max(4, (cw / 2) * 2);
    if (ch >= full_h_tok && cw >= full_w_tok) {
        return plan;
    }
    ch = std::min(ch, full_h_tok);
    cw = std::min(cw, full_w_tok);

    const float r = std::sqrt(static_cast<float>(full_h_tok * full_w_tok) /
                              static_cast<float>(ch * cw));
    const SpectralStage coarse{ch, cw, r};

    int coarse_steps = 1;
    if (steps == 2) {
        coarse_steps = 1; // Step 0 coarse, Step 1 full
    } else if (steps == 4) {
        // When LiteCa is also active, run Step 0 coarse -> Step 1 full anchor -> Step 2 LiteCa skip -> Step 3 full!
        coarse_steps = liteca_active ? 1 : 2;
    } else {
        coarse_steps = std::max(1, steps / 2);
    }

    for (int s = 0; s < coarse_steps && s < steps - 1; ++s) {
        plan[static_cast<std::size_t>(s)] = coarse;
    }
    return plan;
}

void shrink_video_latent_dct(const float* src, int t_lat,
                             int in_h_tok, int in_w_tok,
                             int out_h_tok, int out_w_tok,
                             bool preserve_signal_amplitude,
                             std::vector<float>& dst) {
    const std::size_t out_total = static_cast<std::size_t>(t_lat) * out_h_tok * out_w_tok * kPatchDim;
    dst.assign(out_total, 0.0f);
    if (in_h_tok == out_h_tok && in_w_tok == out_w_tok) {
        std::memcpy(dst.data(), src, out_total * sizeof(float));
        return;
    }

    const int in_h = in_h_tok * 2;
    const int in_w = in_w_tok * 2;
    const int out_h = out_h_tok * 2;
    const int out_w = out_w_tok * 2;

    const std::vector<float> Ph = build_dct_shrink_matrix(out_h, in_h);
    const std::vector<float> Pw = build_dct_shrink_matrix(out_w, in_w);
    const float amp_scale = preserve_signal_amplitude
                                ? std::sqrt(static_cast<float>(out_h * out_w) / static_cast<float>(in_h * in_w))
                                : 1.0f;

    const int planes = t_lat * kLatentC;
    ThreadPool::global().parallel_for(planes, [&](int, int p0, int p1) {
        std::vector<float> X(static_cast<std::size_t>(in_h) * in_w);
        std::vector<float> tmp(static_cast<std::size_t>(out_h) * in_w);
        std::vector<float> Y(static_cast<std::size_t>(out_h) * out_w);

        for (int p = p0; p < p1; ++p) {
            const int t = p / kLatentC;
            const int c = p % kLatentC;

            // Unpatchify [t, in_h_tok, in_w_tok, 96] -> X[in_h, in_w] (patch order: (c*2+dy)*2+dx)
            const std::size_t t_base = static_cast<std::size_t>(t) * in_h_tok * in_w_tok;
            for (int hy = 0; hy < in_h_tok; ++hy) {
                for (int wx = 0; wx < in_w_tok; ++wx) {
                    const float* tok = src + (t_base + static_cast<std::size_t>(hy) * in_w_tok + wx) * kPatchDim + c * 4;
                    X[static_cast<std::size_t>(hy * 2 + 0) * in_w + (wx * 2 + 0)] = tok[0];
                    X[static_cast<std::size_t>(hy * 2 + 0) * in_w + (wx * 2 + 1)] = tok[1];
                    X[static_cast<std::size_t>(hy * 2 + 1) * in_w + (wx * 2 + 0)] = tok[2];
                    X[static_cast<std::size_t>(hy * 2 + 1) * in_w + (wx * 2 + 1)] = tok[3];
                }
            }

            // tmp[out_h, in_w] = Ph[out_h, in_h] * X[in_h, in_w]
            for (int oh = 0; oh < out_h; ++oh) {
                const float* ph_row = Ph.data() + static_cast<std::size_t>(oh) * in_h;
                float* tmp_row = tmp.data() + static_cast<std::size_t>(oh) * in_w;
                std::memset(tmp_row, 0, static_cast<std::size_t>(in_w) * sizeof(float));
                for (int ih = 0; ih < in_h; ++ih) {
                    const float a = ph_row[ih];
                    const float* x_row = X.data() + static_cast<std::size_t>(ih) * in_w;
                    for (int iw = 0; iw < in_w; ++iw) tmp_row[iw] += a * x_row[iw];
                }
            }

            // Y[out_h, out_w] = tmp[out_h, in_w] * Pw[out_w, in_w]^T * amp_scale
            for (int oh = 0; oh < out_h; ++oh) {
                const float* tmp_row = tmp.data() + static_cast<std::size_t>(oh) * in_w;
                float* y_row = Y.data() + static_cast<std::size_t>(oh) * out_w;
                for (int ow = 0; ow < out_w; ++ow) {
                    const float* pw_row = Pw.data() + static_cast<std::size_t>(ow) * in_w;
                    float acc = 0.0f;
                    for (int iw = 0; iw < in_w; ++iw) acc += tmp_row[iw] * pw_row[iw];
                    y_row[ow] = acc * amp_scale;
                }
            }

            // Repatchify Y[out_h, out_w] -> dst[t, out_h_tok, out_w_tok, 96]
            const std::size_t out_t_base = static_cast<std::size_t>(t) * out_h_tok * out_w_tok;
            for (int hy = 0; hy < out_h_tok; ++hy) {
                for (int wx = 0; wx < out_w_tok; ++wx) {
                    float* tok = dst.data() + (out_t_base + static_cast<std::size_t>(hy) * out_w_tok + wx) * kPatchDim + c * 4;
                    tok[0] = Y[static_cast<std::size_t>(hy * 2 + 0) * out_w + (wx * 2 + 0)];
                    tok[1] = Y[static_cast<std::size_t>(hy * 2 + 0) * out_w + (wx * 2 + 1)];
                    tok[2] = Y[static_cast<std::size_t>(hy * 2 + 1) * out_w + (wx * 2 + 0)];
                    tok[3] = Y[static_cast<std::size_t>(hy * 2 + 1) * out_w + (wx * 2 + 1)];
                }
            }
        }
    });
}

void grow_video_latent_dct(const float* src, int t_lat,
                           int in_h_tok, int in_w_tok,
                           int out_h_tok, int out_w_tok,
                           bool preserve_signal_amplitude,
                           std::vector<float>& dst) {
    const std::size_t out_total = static_cast<std::size_t>(t_lat) * out_h_tok * out_w_tok * kPatchDim;
    dst.assign(out_total, 0.0f);
    if (in_h_tok == out_h_tok && in_w_tok == out_w_tok) {
        std::memcpy(dst.data(), src, out_total * sizeof(float));
        return;
    }

    const int in_h = in_h_tok * 2;
    const int in_w = in_w_tok * 2;
    const int out_h = out_h_tok * 2;
    const int out_w = out_w_tok * 2;

    // Ph[in_h, out_h], Pw[in_w, out_w]; grow computes X = Ph^T * Y * Pw
    const std::vector<float> Ph = build_dct_shrink_matrix(in_h, out_h);
    const std::vector<float> Pw = build_dct_shrink_matrix(in_w, out_w);
    const float amp_scale = preserve_signal_amplitude
                                ? std::sqrt(static_cast<float>(out_h * out_w) / static_cast<float>(in_h * in_w))
                                : 1.0f;

    const int planes = t_lat * kLatentC;
    ThreadPool::global().parallel_for(planes, [&](int, int p0, int p1) {
        std::vector<float> Y(static_cast<std::size_t>(in_h) * in_w);
        std::vector<float> tmp(static_cast<std::size_t>(out_h) * in_w);
        std::vector<float> X(static_cast<std::size_t>(out_h) * out_w);

        for (int p = p0; p < p1; ++p) {
            const int t = p / kLatentC;
            const int c = p % kLatentC;

            const std::size_t in_t_base = static_cast<std::size_t>(t) * in_h_tok * in_w_tok;
            for (int hy = 0; hy < in_h_tok; ++hy) {
                for (int wx = 0; wx < in_w_tok; ++wx) {
                    const float* tok = src + (in_t_base + static_cast<std::size_t>(hy) * in_w_tok + wx) * kPatchDim + c * 4;
                    Y[static_cast<std::size_t>(hy * 2 + 0) * in_w + (wx * 2 + 0)] = tok[0];
                    Y[static_cast<std::size_t>(hy * 2 + 0) * in_w + (wx * 2 + 1)] = tok[1];
                    Y[static_cast<std::size_t>(hy * 2 + 1) * in_w + (wx * 2 + 0)] = tok[2];
                    Y[static_cast<std::size_t>(hy * 2 + 1) * in_w + (wx * 2 + 1)] = tok[3];
                }
            }

            // tmp[out_h, in_w] = Ph[in_h, out_h]^T * Y[in_h, in_w]
            std::fill(tmp.begin(), tmp.end(), 0.0f);
            for (int ih = 0; ih < in_h; ++ih) {
                const float* ph_row = Ph.data() + static_cast<std::size_t>(ih) * out_h;
                const float* y_row = Y.data() + static_cast<std::size_t>(ih) * in_w;
                for (int oh = 0; oh < out_h; ++oh) {
                    const float a = ph_row[oh];
                    float* tmp_row = tmp.data() + static_cast<std::size_t>(oh) * in_w;
                    for (int iw = 0; iw < in_w; ++iw) tmp_row[iw] += a * y_row[iw];
                }
            }

            // X[out_h, out_w] = tmp[out_h, in_w] * Pw[in_w, out_w] * amp_scale
            for (int oh = 0; oh < out_h; ++oh) {
                const float* tmp_row = tmp.data() + static_cast<std::size_t>(oh) * in_w;
                float* x_row = X.data() + static_cast<std::size_t>(oh) * out_w;
                std::memset(x_row, 0, static_cast<std::size_t>(out_w) * sizeof(float));
                for (int iw = 0; iw < in_w; ++iw) {
                    const float a = tmp_row[iw] * amp_scale;
                    const float* pw_row = Pw.data() + static_cast<std::size_t>(iw) * out_w;
                    for (int ow = 0; ow < out_w; ++ow) x_row[ow] += a * pw_row[ow];
                }
            }

            const std::size_t out_t_base = static_cast<std::size_t>(t) * out_h_tok * out_w_tok;
            for (int hy = 0; hy < out_h_tok; ++hy) {
                for (int wx = 0; wx < out_w_tok; ++wx) {
                    float* tok = dst.data() + (out_t_base + static_cast<std::size_t>(hy) * out_w_tok + wx) * kPatchDim + c * 4;
                    tok[0] = X[static_cast<std::size_t>(hy * 2 + 0) * out_w + (wx * 2 + 0)];
                    tok[1] = X[static_cast<std::size_t>(hy * 2 + 0) * out_w + (wx * 2 + 1)];
                    tok[2] = X[static_cast<std::size_t>(hy * 2 + 1) * out_w + (wx * 2 + 0)];
                    tok[3] = X[static_cast<std::size_t>(hy * 2 + 1) * out_w + (wx * 2 + 1)];
                }
            }
        }
    });
}

} // namespace pih3
