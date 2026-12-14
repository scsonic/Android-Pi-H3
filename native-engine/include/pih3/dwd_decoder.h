#pragma once

#include "pih3/safetensors.h"

#include <string>
#include <vector>

namespace pih3 {

// Pure C++ 5-latent windowed SolH3DWDHead decoder (loads Lakonik/pi-H3 .safetensors directly, zero MNN!).
// Bit-exact port of Tela's SolH3DWDHead (dwd_norm_out -> feature_expand -> 8-block shifted-window 3D RoPE
// SwiGLU refiner -> norm_out -> first_frame_proj_out / proj_out -> unpatchify_rgb).
class SolH3DwdDecoder {
public:
    explicit SolH3DwdDecoder(const std::string& dwd_safetensors_path);

    bool is_valid() const noexcept { return valid_; }

    // Decode `video_features` [t_lat * h_tok * w_tok, 5376] into `out_dir/frame_%04d.ppm`.
    // `final_t_emb` is the 8-float timestep embedding from `adaln_t_table` at the last DiT step's `t_v = 1 - sigma_last`.
    int decode_to_ppm(const std::vector<float>& video_features,
                      int t_lat, int h_tok, int w_tok,
                      const float* final_t_emb,
                      const std::string& out_dir) const;

private:
    const TensorView* find_opt(const std::string& name) const;
    void linear_fp16_or_bf16(const float* x, int M, int K, const TensorView* w, const TensorView* b, float* y) const;

    SafetensorsFile st_;
    bool valid_ = false;
};

} // namespace pih3
