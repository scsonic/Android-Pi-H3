#pragma once

#include <cstdint>
#include <vector>

namespace pih3 {

enum class SpectralMode : std::uint8_t {
    Off,   // Full resolution on every step
    On,    // Balanced Spectral Tracing (0.75x spatial on early steps -> 1.0x final)
    Speed, // Aggressive Spectral Tracing (0.625x spatial on early steps -> 1.0x final)
};

struct SpectralStage {
    int h_tok = 0;
    int w_tok = 0;
    float area_ratio_to_full = 1.0f; // sqrt((full_h * full_w) / (h_tok * w_tok)) >= 1.0
};

// Plan per-step spatial token grid (h_tok, w_tok). Final step is ALWAYS full resolution.
std::vector<SpectralStage> plan_spectral_stages(SpectralMode mode, int steps,
                                                int full_h_tok, int full_w_tok,
                                                bool liteca_active);

// SNR-matched timestep alignment on resolution ratio r:
//   kappa(sigma, r) = r / (1 + (r - 1) * sigma),  aligned = sigma * kappa(sigma, r)
float spectral_align_sigma(float sigma, float ratio) noexcept;

// Orthonormal 2D DCT-II shrink: [t_lat, in_h_tok, in_w_tok, 96] -> [t_lat, out_h_tok, out_w_tok, 96]
// - preserve_signal_amplitude=false: keeps unit variance for Gaussian noise eps ~ N(0, I)
// - preserve_signal_amplitude=true:  keeps DC/signal amplitude for clean latents (e.g. cond_latents)
void shrink_video_latent_dct(const float* src, int t_lat,
                             int in_h_tok, int in_w_tok,
                             int out_h_tok, int out_w_tok,
                             bool preserve_signal_amplitude,
                             std::vector<float>& dst);

// Orthonormal 2D DCT-II grow (zero-padded high frequencies):
// [t_lat, in_h_tok, in_w_tok, 96] -> [t_lat, out_h_tok, out_w_tok, 96]
// - preserve_signal_amplitude=true: preserves clean x0 signal amplitude across resolution jump
void grow_video_latent_dct(const float* src, int t_lat,
                           int in_h_tok, int in_w_tok,
                           int out_h_tok, int out_w_tok,
                           bool preserve_signal_amplitude,
                           std::vector<float>& dst);

} // namespace pih3
