#include "pih3/cache_plan.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace pih3 {

void StepCacheState::reset() {
    prev_denoised.clear();
    prev2_denoised.clear();
    prev_mod_input.clear();
    accumulated_rel_l1 = 0.0f;
    has_prev = false;
    has_prev2 = false;
}

bool StepCacheState::should_skip_step(int step, int total_steps, const float* current_mod_input, std::size_t mod_count) {
    if (mode == StepCacheMode::Off) return false;
    // Match Tela plan/make.cpp:244 — never skip steps when total_steps < 5 (2-step & 4-step must run all steps!)
    if (total_steps < 5 || step < 3 || step >= total_steps - 1) return false;

    if (mode == StepCacheMode::TaylorSeer) {
        // Tela rule: TaylorSeer forecasts step == total_steps - 2 once prev & prev2 exist (e.g., step 2 of 4-step!)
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

void StepCacheState::forecast_denoised(float* denoised_out, std::size_t count) const {
    if (mode == StepCacheMode::TaylorSeer && has_prev && has_prev2 &&
        prev_denoised.size() == count && prev2_denoised.size() == count) {
        // Tela TaylorSeer 2nd-order extrapolation: out = prev + alpha * (prev - prev2)
        const float a = taylor_alpha;
        for (std::size_t i = 0; i < count; ++i) {
            const float p1 = prev_denoised[i];
            const float p2 = prev2_denoised[i];
            denoised_out[i] = p1 + a * (p1 - p2);
        }
    } else if (has_prev && prev_denoised.size() == count) {
        std::memcpy(denoised_out, prev_denoised.data(), count * sizeof(float));
    }
}

void StepCacheState::record_step(const float* denoised, std::size_t count, const float* mod_input, std::size_t mod_count) {
    if (mode == StepCacheMode::Off) return;
    if (has_prev) {
        prev2_denoised = prev_denoised;
        has_prev2 = true;
    }
    prev_denoised.assign(denoised, denoised + count);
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
