#include "pih3/cache_plan.h"
#include "pih3/dtypes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <numeric>

namespace pih3 {

void StepCacheState::reset() {
    prev_denoised.clear();
    prev2_denoised.clear();
    prev_mod_input.clear();
    liteca_anchors.clear();
    accumulated_rel_l1 = 0.0f;
    consecutive_skips = 0;
    has_prev = false;
    has_prev2 = false;
}

std::vector<float> StepCacheState::make_liteca_signature(const float* hidden_in, std::size_t count, float sigma) {
    constexpr std::size_t kSigDim = 256;
    std::vector<float> sig(kSigDim, 0.0f);
    if (!hidden_in || count == 0) {
        sig[0] = sigma;
        return sig;
    }
    const std::size_t bins = kSigDim - 1;
    const std::size_t stride = std::max<std::size_t>(1, count / bins);
    for (std::size_t b = 0; b < bins; ++b) {
        const std::size_t s0 = b * stride;
        const std::size_t s1 = std::min(count, s0 + stride);
        if (s0 >= count) break;
        double sum = 0.0;
        const std::size_t step = std::max<std::size_t>(1, (s1 - s0) / 16);
        std::size_t n = 0;
        for (std::size_t i = s0; i < s1; i += step) {
            sum += hidden_in[i];
            ++n;
        }
        sig[b] = n > 0 ? static_cast<float>(sum / static_cast<double>(n)) : 0.0f;
    }
    sig[bins] = sigma;
    return sig;
}

bool StepCacheState::should_skip_step(int step, int total_steps, const float* current_mod_input, std::size_t mod_count) {
    if (mode == StepCacheMode::Off) return false;
    // Never skip step 0 or the final step (final step must always run full 50 layers for crisp detail)
    if (total_steps <= 2 || step <= 0 || step >= total_steps - 1) return false;

    if (mode == StepCacheMode::LiteCa) {
        if (liteca_anchors.empty()) return false;
        // 4-step (pi-H3 4-step / Ref2VA 4-step): skip step 2 (3rd of 4 steps) once >=1 anchor exists at this resolution
        if (total_steps == 4) {
            if (step == 2 && consecutive_skips == 0) {
                ++consecutive_skips;
                return true;
            }
            return false;
        }
        // 5+ steps: warmup first 2 steps, then alternate skip/compute (max 1 consecutive skip)
        if (step >= 2 && consecutive_skips == 0) {
            ++consecutive_skips;
            return true;
        }
        return false;
    }

    // TeaCache / TaylorSeer keep Tela plan/make.cpp:244 conservative threshold (total_steps >= 5)
    if (total_steps < 5 || step < 3) return false;

    if (mode == StepCacheMode::TaylorSeer) {
        return has_prev && has_prev2 && (step == total_steps - 2);
    }

    if (mode == StepCacheMode::TeaCache) {
        if (!has_prev || !current_mod_input || prev_mod_input.size() != mod_count || mod_count == 0) {
            return false;
        }
        double diff_sum = 0.0, ref_sum = 0.0;
        for (std::size_t i = 0; i < mod_count; ++i) {
            diff_sum += std::fabs(current_mod_input[i] - prev_mod_input[i]);
            ref_sum += std::fabs(prev_mod_input[i]);
        }
        const float rel_l1 = static_cast<float>(diff_sum / std::max(1e-8, ref_sum));
        accumulated_rel_l1 += rel_l1;
        if (accumulated_rel_l1 < tea_rel_l1_thresh) {
            return true;
        }
        accumulated_rel_l1 = 0.0f;
        return false;
    }
    return false;
}

void StepCacheState::forecast_denoised(float* hidden_in_out, std::size_t count, float sigma) const {
    if (mode == StepCacheMode::LiteCa && !liteca_anchors.empty()) {
        // Filter anchors matching current token count (safety guard against resolution mismatch)
        std::vector<const LiteCaAnchor*> valid;
        for (const auto& a : liteca_anchors) {
            if (a.residual_f16.size() == count) valid.push_back(&a);
        }
        if (valid.empty()) return;

        const int k = static_cast<int>(valid.size());
        std::vector<float> cur_sig = make_liteca_signature(hidden_in_out, count, sigma);
        std::vector<double> w(static_cast<std::size_t>(k), 0.0);

        if (k == 1) {
            // Single-anchor TTC (e.g., 4-step after Spectral resolution jump at step 1):
            // scaled residual reuse with gentle clamping around 1.0
            double num = 0.0, den = 0.0;
            for (std::size_t i = 0; i < cur_sig.size(); ++i) {
                num += static_cast<double>(valid[0]->sig[i]) * static_cast<double>(cur_sig[i]);
                den += static_cast<double>(valid[0]->sig[i]) * static_cast<double>(valid[0]->sig[i]);
            }
            double ratio = (den > 1e-12) ? (num / den) : 1.0;
            w[0] = std::max(0.75, std::min(1.25, ratio));
        } else {
            // Solve tiny k x k ridge system (G + lambda * I) w = b via Gaussian elimination (k <= 3)
            double G[4][4] = {{0.0}};
            double b[4] = {0.0};
            double trace = 0.0;
            for (int i = 0; i < k; ++i) {
                for (int j = 0; j < k; ++j) {
                    double dot = 0.0;
                    for (std::size_t d = 0; d < cur_sig.size(); ++d) {
                        dot += static_cast<double>(valid[i]->sig[d]) * static_cast<double>(valid[j]->sig[d]);
                    }
                    G[i][j] = dot;
                }
                trace += G[i][i];
                double bi = 0.0;
                for (std::size_t d = 0; d < cur_sig.size(); ++d) {
                    bi += static_cast<double>(valid[i]->sig[d]) * static_cast<double>(cur_sig[d]);
                }
                b[i] = bi;
            }
            const double lambda = 1e-2 * (trace / static_cast<double>(k) + 1e-6);
            for (int i = 0; i < k; ++i) G[i][i] += lambda;

            // Gaussian elimination with partial pivoting
            double A[4][5] = {{0.0}};
            for (int i = 0; i < k; ++i) {
                for (int j = 0; j < k; ++j) A[i][j] = G[i][j];
                A[i][k] = b[i];
            }
            for (int col = 0; col < k; ++col) {
                int piv = col;
                for (int r = col + 1; r < k; ++r) {
                    if (std::fabs(A[r][col]) > std::fabs(A[piv][col])) piv = r;
                }
                if (piv != col) {
                    for (int j = col; j <= k; ++j) std::swap(A[col][j], A[piv][j]);
                }
                double diag = A[col][col];
                if (std::fabs(diag) < 1e-12) continue;
                for (int r = col + 1; r < k; ++r) {
                    double f = A[r][col] / diag;
                    for (int j = col; j <= k; ++j) A[r][j] -= f * A[col][j];
                }
            }
            for (int i = k - 1; i >= 0; --i) {
                double s = A[i][k];
                for (int j = i + 1; j < k; ++j) s -= A[i][j] * w[j];
                w[i] = (std::fabs(A[i][i]) > 1e-12) ? (s / A[i][i]) : (i == k - 1 ? 1.0 : 0.0);
            }
            // Clamp weights for numerical stability on distilled 4-step models
            double wsum = 0.0;
            for (int i = 0; i < k; ++i) {
                w[i] = std::max(-0.5, std::min(1.5, w[i]));
                wsum += w[i];
            }
            if (std::fabs(wsum) < 0.25) {
                for (int i = 0; i < k; ++i) w[i] = (i == k - 1) ? 1.0 : 0.0;
            }
        }

        std::printf("[LiteCa] TTC ridge forecast (k=%d, sigma=%.4f, weights=[", k, sigma);
        for (int i = 0; i < k; ++i) std::printf("%s%.3f", i ? ", " : "", w[i]);
        std::printf("])\n");

        // hidden_out = hidden_in + sum_j w_j * R_j
        for (int j = 0; j < k; ++j) {
            const float wj = static_cast<float>(w[j]);
            const std::uint16_t* rj = valid[j]->residual_f16.data();
            for (std::size_t i = 0; i < count; ++i) {
                hidden_in_out[i] += wj * fp16_to_f32(rj[i]);
            }
        }
        return;
    }

    if (mode == StepCacheMode::TaylorSeer && has_prev && has_prev2 &&
        prev_denoised.size() == count && prev2_denoised.size() == count) {
        const float a = taylor_alpha;
        for (std::size_t i = 0; i < count; ++i) {
            const float p1 = prev_denoised[i];
            const float p2 = prev2_denoised[i];
            hidden_in_out[i] = p1 + a * (p1 - p2);
        }
    } else if (has_prev && prev_denoised.size() == count) {
        std::memcpy(hidden_in_out, prev_denoised.data(), count * sizeof(float));
    }
}

void StepCacheState::record_step(const float* hidden_in, const float* hidden_out, std::size_t count,
                                 const float* mod_input, std::size_t mod_count, float sigma) {
    if (mode == StepCacheMode::Off) return;
    consecutive_skips = 0;

    if (mode == StepCacheMode::LiteCa) {
        if (!hidden_in || !hidden_out || count == 0) return;
        LiteCaAnchor anchor;
        anchor.sigma = sigma;
        anchor.sig = make_liteca_signature(hidden_in, count, sigma);
        anchor.residual_f16.resize(count);
        for (std::size_t i = 0; i < count; ++i) {
            anchor.residual_f16[i] = f32_to_fp16(hidden_out[i] - hidden_in[i]);
        }
        if (static_cast<int>(liteca_anchors.size()) >= liteca_max_rank) {
            liteca_anchors.erase(liteca_anchors.begin());
        }
        liteca_anchors.push_back(std::move(anchor));
        return;
    }

    if (has_prev) {
        prev2_denoised = prev_denoised;
        has_prev2 = true;
    }
    prev_denoised.assign(hidden_out, hidden_out + count);
    has_prev = true;
    if (mod_input && mod_count > 0) {
        prev_mod_input.assign(mod_input, mod_input + mod_count);
    }
}

PcrgResult codecopsd_pcrg_assign(const float* latent, int T, int H, int W, int C, float rho, float sigma) {
    const int total = T * H * W;
    PcrgResult res;
    res.tiers.assign(static_cast<std::size_t>(total), PcrgTier::Keep);
    if (total <= 0 || C <= 0) return res;

    // Score each token by local spatial-temporal gradient magnitude (high gradient = informative, low = redundant)
    std::vector<std::pair<float, int>> scores(static_cast<std::size_t>(total));
    for (int t = 0; t < T; ++t) {
        for (int y = 0; y < H; ++y) {
            for (int x = 0; x < W; ++x) {
                const int idx = (t * H + y) * W + x;
                const float* cur = latent + static_cast<std::size_t>(idx) * C;
                float grad = 0.0f;
                int neighbors = 0;
                auto add_diff = [&](int ny, int nx, int nt) {
                    const int nidx = (nt * H + ny) * W + nx;
                    const float* nb = latent + static_cast<std::size_t>(nidx) * C;
                    float d2 = 0.0f;
                    for (int c = 0; c < C; ++c) {
                        float diff = cur[c] - nb[c];
                        d2 += diff * diff;
                    }
                    grad += std::sqrt(d2);
                    ++neighbors;
                };
                if (x + 1 < W) add_diff(y, x + 1, t);
                if (y + 1 < H) add_diff(y + 1, x, t);
                if (t > 0) add_diff(y, x, t - 1);
                scores[idx] = {neighbors > 0 ? (grad / static_cast<float>(neighbors)) : 1.0f, idx};
            }
        }
    }

    // Sort descending by informativeness
    std::sort(scores.begin(), scores.end(), [](const auto& a, const auto& b) { return a.first > b.first; });

    const int n_keep = std::max(1, std::min(total, static_cast<int>(std::lround(total * rho))));
    const int n_rem = total - n_keep;
    const int n_cache = static_cast<int>(std::lround(n_rem * sigma));

    res.kept_indices.reserve(static_cast<std::size_t>(n_keep + n_cache));
    for (int i = 0; i < total; ++i) {
        const int idx = scores[i].second;
        if (i < n_keep) {
            res.tiers[idx] = PcrgTier::Keep;
            ++res.keep_count;
            res.kept_indices.push_back(idx);
        } else if (i < n_keep + n_cache) {
            res.tiers[idx] = PcrgTier::Cache;
            ++res.cache_count;
            res.kept_indices.push_back(idx);
        } else {
            res.tiers[idx] = PcrgTier::Prune;
            ++res.prune_count;
        }
    }
    std::sort(res.kept_indices.begin(), res.kept_indices.end());
    return res;
}

} // namespace pih3
