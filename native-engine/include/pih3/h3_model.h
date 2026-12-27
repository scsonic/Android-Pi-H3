#pragma once

#include "pih3/attention.h"
#include "pih3/cache_plan.h"
#include "pih3/dtypes.h"
#include "pih3/safetensors.h"
#include "pih3/spectral_trace.h"
#include "pih3/tgpu_format.h"
#include "pih3/w4a8.h"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace pih3 {

enum class ModelVariant : std::uint8_t {
    PiH3_2Step,   // pi-H3 1.5 2-step (T2VA / I2VA / FL2VA) + 5-latent DWD head
    PiH3_4Step,   // pi-H3 1.5 4-step (T2VA / I2VA / FL2VA) + TeaCache / TaylorSeer
    Ref2VA_4Step, // MiniMax-H3 Ref2VA 4-step INT4 W4A8 + CodecOPSD / PCRG + TeaCache / TaylorSeer
};

enum class ComputeBackend : std::uint8_t {
    NeonI8mm,     // ARM64 NEON SMMLA (i8mm) / SDOT — fastest on Snapdragon 8 Gen 2 (260+ GOPS)
    OpenCL,       // Qualcomm Adreno OpenCL
    HybridHetero, // Concurrent ARM64 i8mm + Adreno OpenCL split across M rows
};

struct H3RunConfig {
    ModelVariant variant = ModelVariant::PiH3_2Step;
    ComputeBackend backend = ComputeBackend::NeonI8mm;
    AttentionConfig attn{};
    StepCacheMode step_cache = StepCacheMode::Off;
    SpectralMode spectral = SpectralMode::Off;
    float tea_rel_l1_thresh = 0.15f;
    float taylor_alpha = -0.15f;
    bool enable_codecopsd = true; // Active for Ref2VA / I2VA reference token pruning
    float pcrg_rho = 0.70f;
    float pcrg_sigma = 0.40f;

    int width = 640;
    int height = 832;
    int frames = 124; // Aligned to 17k + 5
    int steps = 2;    // 2 or 4
    int seed = 42;
    int ring_slots = 2; // Double-buffered streaming slots (flat < 2.2 GB RAM)
    int ffn_chunk = 2048;
    bool enable_audio = true;
};

struct H3Progress {
    int step = 0;
    int total_steps = 0;
    int layer = 0;
    int total_layers = 50;
    double layer_ms = 0.0;
    std::string stage;
    std::string message;
};

using H3ProgressCallback = std::function<void(const H3Progress&)>;

// Official MiniMax-H3 / pi-H3 / Tela W4A8 constants (verified directly from sfumato-ai/MiniMax-H3-INT4)
inline constexpr int kH3Layers = 50;
inline constexpr int kH3Hidden = 5376;                  // 21 * 256
inline constexpr int kH3TextDim = 5120;                 // Qwen3-VL + ClipProj input dim
inline constexpr int kH3Heads = 56;
inline constexpr int kH3HeadDim = 128;
inline constexpr int kH3InnerDim = kH3Heads * kH3HeadDim; // 7168
inline constexpr int kH3FfnDim = 14336;                 // 56 * 256 (mlp.fc1 is 28672 x 5376)
inline constexpr int kH3VideoPatchDim = 96;             // 24 * 2 * 2
inline constexpr int kH3AudioDim = 32;                  // audio_patch_proj [5376, 32]
inline constexpr int kH3RopeRotDim = 96;

int align_h3_frames(int frames) noexcept;
int h3_video_latent_t(int aligned_frames) noexcept;
float h3_flow_shift(float raw_t, float shift) noexcept;

// Compute exact 96-dim MiniMax-H3 3D MMRoPE tables for [TEXT | COND/REF | AUDIO | VIDEO]
void compute_h3_mmrope(int t_lat, int h_tok, int w_tok, int audio_tokens, int text_tokens,
                       const std::vector<int>& cond_frame_indices,
                       std::vector<float>& cos96, std::vector<float>& sin96);

// Streaming Tela-compatible W4A8 DiT engine:
// Loads official `sfumato-ai/MiniMax-H3-INT4` (.safetensors) directly and streams all 50 blocks via RingFeeder!
class H3StreamingDiT {
public:
    explicit H3StreamingDiT(const std::string& safetensors_path, const std::string& adapter_path = "");

    bool is_valid() const noexcept { return valid_; }
    bool is_tgpu() const noexcept { return tgpu_ != nullptr; }
    bool has_dwd() const noexcept { return tgpu_ != nullptr && tgpu_->has_dwd(); }
    bool has_adapter() const noexcept { return adapter_st_ != nullptr || (tgpu_ != nullptr && (tgpu_->header().flags & 4u) != 0); }
    int num_layers() const noexcept { return num_layers_; }
    bool is_ref2va() const noexcept { return is_ref2va_; }
    int group_size() const noexcept { return tgpu_ ? 256 : (blocks_.empty() ? 256 : blocks_[0].qkv.group_size); }
    int svd_rank() const noexcept { return tgpu_ ? 32 : (blocks_.empty() ? 0 : blocks_[0].qkv.rank); }
    void lookup_final_t_emb(int steps, float out[8]) const noexcept;

    // Run full 2-step or 4-step DiT denoising with exact InProj, AdaLN, RingFeeder streaming,
    // W4A8 GEMM + Fused SwiGLU, Flash/Sage/Spark+PVSkip Attention, TeaCache/TaylorSeer,
    // CodecOPSD/PCRG, and FinalLayer OutProj + Euler Flow update.
    bool denoise(const H3RunConfig& cfg,
                 const std::vector<float>& text_embeds, int text_len,
                 const std::vector<float>& cond_latents, const std::vector<int>& cond_frame_indices,
                 std::vector<float>& final_video_features,
                 std::vector<float>& final_video_latent,
                 std::vector<float>& final_audio_latent,
                 H3ProgressCallback progress_cb = {});

private:
    struct BlockViews {
        TelaW4A8LayerView qkv;
        TelaW4A8LayerView out_proj;
        TelaW4A8LayerView fc1;
        TelaW4A8LayerView fc2;
        const TensorView* q_norm = nullptr;
        const TensorView* k_norm = nullptr;
        const TensorView* norm1 = nullptr;
        const TensorView* norm2 = nullptr;
        const TensorView* adaln_w = nullptr; // BF16/F16 [96768, 8]
        const TensorView* adaln_b = nullptr; // F16  [96768]
        // Optional runtime :branch LoRA overlays (e.g. pi-H3 1.5 2/4-step or AnyFlow2 Ref2VA 4-step)
        const TensorView* qkv_lora_a = nullptr;
        const TensorView* qkv_lora_b = nullptr;
        const TensorView* q_lora_a = nullptr;
        const TensorView* q_lora_b = nullptr;
        const TensorView* k_lora_a = nullptr;
        const TensorView* k_lora_b = nullptr;
        const TensorView* v_lora_a = nullptr;
        const TensorView* v_lora_b = nullptr;
        const TensorView* out_lora_a = nullptr;
        const TensorView* out_lora_b = nullptr;
        const TensorView* fc1_lora_a = nullptr;
        const TensorView* fc1_lora_b = nullptr;
        const TensorView* fc2_lora_a = nullptr;
        const TensorView* fc2_lora_b = nullptr;
        // Optional full FP16/BF16 weight overlays (e.g. pi-H3 DWD blocks 46..49)
        const TensorView* out_proj_overlay = nullptr;
        const TensorView* fc1_overlay = nullptr; // Diffusers [up, gate] order -> swapped SwiGLU
        const TensorView* fc2_overlay = nullptr;
        std::size_t file_begin = 0;
        std::size_t file_end = 0;
    };

    const TensorView* find_tensor(const std::string& suffix) const;
    const TensorView* find_adapter_tensor(const std::string& name) const;
    void compute_adaln_mod(const BlockViews& blk, float t_val, std::vector<float>& mod_out) const;
    void run_linear(const H3RunConfig& cfg, const float* x, int M, const TelaW4A8LayerView& lv, float* y,
                    const TensorView* lora_a = nullptr, const TensorView* lora_b = nullptr,
                    bool swap_lora_halves = false) const;
    void run_swiglu(const H3RunConfig& cfg, const float* x, int M, const TelaW4A8LayerView& lv, float* y,
                    const TensorView* lora_a = nullptr, const TensorView* lora_b = nullptr) const;
    void run_dense_proj(const float* x, int M, int K, const TensorView* w, const TensorView* b, float* y) const;
    void run_dense_swiglu_swapped(const float* x, int M, int K, const TensorView* w, float* y) const;
    void add_lora_branch(const float* x, int M, int K, const TensorView* lora_a, const TensorView* lora_b,
                         float* y, int y_stride = 0, int y_col_offset = 0, bool swap_halves = false) const;
    void add_horizon_basis_branch(const float* x, int M, int K, int out_dim,
                                  const TensorView* basis_a, const TensorView* basis_b,
                                  float sigma_cur, float sigma_next, float shift, float* y) const;

    std::unique_ptr<SafetensorsFile> st_;
    std::unique_ptr<SafetensorsFile> adapter_st_;
    std::unique_ptr<TgpuFile> tgpu_;
    std::vector<BlockViews> blocks_;
    const TensorView* adaln_t_table_ = nullptr; // F32 [1025, 8]
    const TensorView* video_patch_w_ = nullptr;
    const TensorView* video_patch_b_ = nullptr;
    const TensorView* audio_patch_w_ = nullptr;
    const TensorView* audio_patch_b_ = nullptr;
    const TensorView* cond_proj_w_ = nullptr;
    const TensorView* cond_proj_b_ = nullptr;
    const TensorView* final_adaln_w_ = nullptr;
    const TensorView* final_adaln_b_ = nullptr;
    const TensorView* final_norm_w_ = nullptr;
    const TensorView* final_vid_w_ = nullptr;
    const TensorView* final_vid_b_ = nullptr;
    const TensorView* final_aud_w_ = nullptr;
    const TensorView* final_aud_b_ = nullptr;
    // AnyFlow 2.0 triangular Horizon Basis head (proj_out.basis_proj / audio_proj_out.basis_proj)
    const TensorView* vid_basis_a_ = nullptr;
    const TensorView* vid_basis_b_ = nullptr;
    const TensorView* aud_basis_a_ = nullptr;
    const TensorView* aud_basis_b_ = nullptr;

    int num_layers_ = 0;
    bool is_ref2va_ = false;
    bool valid_ = false;
};

} // namespace pih3
