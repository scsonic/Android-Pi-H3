#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace pih3 {

enum class StepCacheMode : std::uint8_t {
    Off,
    TeaCache,   // Relative L1 threshold caching
    TaylorSeer, // 2nd-order forecast using prev & prev2 states (Tela default alpha = -0.15)
    LiteCa,     // Low-rank FP16 residual cache + tiny kxk ridge TTC solver (Tela LiteCa, works on 4-step+)
};

// TeaCache, TaylorSeer & LiteCa step-level accelerator (ported from sfumato-ai/tela)
struct StepCacheState {
    StepCacheMode mode = StepCacheMode::Off;
    float tea_rel_l1_thresh = 0.15f;
    float taylor_alpha = -0.15f;
    int liteca_max_rank = 3;

    // TeaCache / TaylorSeer buffers
    std::vector<float> prev_denoised;
    std::vector<float> prev2_denoised;
    std::vector<float> prev_mod_input;
    float accumulated_rel_l1 = 0.0f;
    bool has_prev = false;
    bool has_prev2 = false;

    // LiteCa compact FP16 residual anchors (R_j = hidden_out - hidden_in) + 256-dim signatures
    struct LiteCaAnchor {
        std::vector<std::uint16_t> residual_f16;
        std::vector<float> sig;
        float sigma = 0.0f;
    };
    std::vector<LiteCaAnchor> liteca_anchors;
    int consecutive_skips = 0;

    void reset();

    // Build a compact 256-dim signature from hidden_in + current sigma for LiteCa ridge TTC.
    static std::vector<float> make_liteca_signature(const float* hidden_in, std::size_t count, float sigma);

    // Returns true if current step can be skipped/forecasted without running the 50 DiT layers!
    // Never skips step 0 or final step; safe for 2-step (never skips), 4-step LiteCa (skips step 2), and 6+ steps.
    bool should_skip_step(int step, int total_steps, const float* current_mod_input, std::size_t mod_count);

    // Populate `denoised_out` via TeaCache/TaylorSeer or LiteCa TTC residual forecast:
    //   LiteCa: hidden_out = hidden_in + sum_j w_j * R_j, where (G + lambda*I) w = b
    void forecast_denoised(float* hidden_in_out, std::size_t count, float sigma = 0.0f) const;

    // Record a freshly computed DiT step output (for LiteCa, pass both hidden_in and hidden_out!)
    void record_step(const float* hidden_in, const float* hidden_out, std::size_t count,
                     const float* mod_input, std::size_t mod_count, float sigma = 0.0f);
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
