#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pih3 {

enum class StepCacheMode : std::uint8_t {
    Off,
    TeaCache,   // Relative L1 threshold caching (effective on 4-step pi-H3 & 4-step Ref2VA)
    TaylorSeer, // 2nd-order x0 forecast using prev & prev2 denoised states (Tela default alpha = -0.15)
};

// TeaCache & TaylorSeer step-level accelerator (ported directly from sfumato-ai/tela plan/cache + dit_sampler)
struct StepCacheState {
    StepCacheMode mode = StepCacheMode::Off;
    float tea_rel_l1_thresh = 0.15f;
    float taylor_alpha = -0.15f;

    std::vector<float> prev_denoised;
    std::vector<float> prev2_denoised;
    std::vector<float> prev_mod_input;
    float accumulated_rel_l1 = 0.0f;
    bool has_prev = false;
    bool has_prev2 = false;

    void reset();

    // Returns true if current step can be skipped/forecasted without running the 50 DiT layers!
    // Never skips step 0 or final step; safe for both 2-step (never skips) and 4-step (skips step 2/3).
    bool should_skip_step(int step, int total_steps, const float* current_mod_input, std::size_t mod_count);

    // Populate `denoised_out` via TeaCache copy or TaylorSeer 2nd-order extrapolation:
    //   x0_forecast = prev + (1 + alpha) * (prev - prev2)  [or Tela damped Taylor step]
    void forecast_denoised(float* denoised_out, std::size_t count) const;

    // Record a freshly computed DiT step output
    void record_step(const float* denoised, std::size_t count, const float* mod_input, std::size_t mod_count);
};

// CodecOPSD / PCRG reference-token pruning (ported from sfumato-ai/tela models/h3/codecopsd)
// Classifies spatial/temporal reference tokens into Keep (active), Cache (static KV reuse), or Prune.
enum class PcrgTier : std::uint8_t { Prune = 0, Cache = 1, Keep = 2 };

struct PcrgResult {
    std::vector<PcrgTier> tiers;
    std::vector<int> kept_indices;
    int keep_count = 0;
    int cache_count = 0;
    int prune_count = 0;
};

// Compute per-token spatial redundancy scores from latent [T, H, W, C] and assign PCRG tiers.
// rho = fraction kept/cached (default 0.70), sigma = fraction of remaining marked Cache vs Prune (0.40).
PcrgResult codecopsd_pcrg_assign(const float* latent, int T, int H, int W, int C,
                                 float rho = 0.70f, float sigma = 0.40f);

} // namespace pih3
