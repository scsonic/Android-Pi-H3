#include "pih3/h3_model.h"
#include "pih3/opencl_runtime.h"
#include "pih3/ring_feeder.h"
#include "pih3/thread_pool.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace pih3 {

int align_h3_frames(int frames) noexcept {
    if (frames <= 5) return 5;
    int k = std::max(0, (frames - 5 + 8) / 17);
    return 17 * k + 5;
}

int h3_video_latent_t(int aligned_frames) noexcept {
    if (aligned_frames <= 1) return 1;
    int k = std::max(0, (aligned_frames - 5) / 17);
    return 5 * k + 2;
}

float h3_flow_shift(float raw_t, float shift) noexcept {
    if (raw_t <= 0.0f) return 0.0f;
    if (raw_t >= 1.0f) return 1.0f;
    return (shift * raw_t) / (1.0f + (shift - 1.0f) * raw_t);
}

void compute_h3_mmrope(int t_lat, int h_tok, int w_tok, int audio_tokens, int text_tokens,
                       const std::vector<int>& cond_frame_indices,
                       std::vector<float>& cos96, std::vector<float>& sin96) {
    const int cond_tokens = static_cast<int>(cond_frame_indices.size()) * h_tok * w_tok;
    const int video_tokens = t_lat * h_tok * w_tok;
    const int total_tokens = text_tokens + cond_tokens + audio_tokens + video_tokens;
    constexpr int kFreqDim = 16;
    constexpr double kTheta = 10000.0;

    double inv_freq[kFreqDim];
    for (int i = 0; i < kFreqDim; ++i) {
        inv_freq[i] = 1.0 / std::pow(kTheta, (2.0 * i) / static_cast<double>(2 * kFreqDim));
    }

    const double h_lat = static_cast<double>(h_tok * 2);
    const double w_lat = static_cast<double>(w_tok * 2);
    const double sqrt_area = std::sqrt(h_lat * w_lat);
    const double h_ratio = h_lat / sqrt_area;
    const double w_ratio = w_lat / sqrt_area;
    const double h_left = (1.0 - h_ratio) * 0.5;
    const double w_left = (1.0 - w_ratio) * 0.5;

    std::vector<double> h_grid(h_tok), w_grid(w_tok);
    for (int h = 0; h < h_tok; ++h) h_grid[h] = (h_left + h * (h_ratio / h_tok)) * 32.0;
    for (int w = 0; w < w_tok; ++w) w_grid[w] = (w_left + w * (w_ratio / w_tok)) * 32.0;

    static constexpr double kFramesPerLatent[5] = {1.0, 4.0, 4.0, 4.0, 4.0};
    constexpr double kRopeRescale = 5.0 / 3.0;
    std::vector<double> t_grid(t_lat, static_cast<double>(text_tokens));
    double accum = static_cast<double>(text_tokens);
    for (int t = 0; t < t_lat; ++t) {
        t_grid[t] = accum;
        accum += kRopeRescale * kFramesPerLatent[t % 5];
    }

    cos96.resize(static_cast<std::size_t>(total_tokens) * kH3RopeRotDim);
    sin96.resize(static_cast<std::size_t>(total_tokens) * kH3RopeRotDim);

    auto fill_row = [&](int tok, double pt, double ph, double pw) {
        float* c = cos96.data() + static_cast<std::size_t>(tok) * kH3RopeRotDim;
        float* s = sin96.data() + static_cast<std::size_t>(tok) * kH3RopeRotDim;
        constexpr int half = 48;
        for (int k = 0; k < kFreqDim; ++k) {
            double at = pt * inv_freq[k], ah = ph * inv_freq[k], aw = pw * inv_freq[k];
            c[k] = c[half + k] = static_cast<float>(std::cos(at));
            s[k] = s[half + k] = static_cast<float>(std::sin(at));
            c[kFreqDim + k] = c[half + kFreqDim + k] = static_cast<float>(std::cos(ah));
            s[kFreqDim + k] = s[half + kFreqDim + k] = static_cast<float>(std::sin(ah));
            c[2 * kFreqDim + k] = c[half + 2 * kFreqDim + k] = static_cast<float>(std::cos(aw));
            s[2 * kFreqDim + k] = s[half + 2 * kFreqDim + k] = static_cast<float>(std::sin(aw));
        }
    };

    int idx = 0;
    for (int tx = 0; tx < text_tokens; ++tx) fill_row(idx++, static_cast<double>(tx), 0.0, 0.0);
    for (int f_idx : cond_frame_indices) {
        double ct = static_cast<double>(text_tokens) + kRopeRescale * static_cast<double>(f_idx);
        for (int h = 0; h < h_tok; ++h)
            for (int w = 0; w < w_tok; ++w)
                fill_row(idx++, ct, h_grid[h], w_grid[w]);
    }
    const int audio_per_ch = std::max(1, audio_tokens / 2);
    for (int a = 0; a < audio_tokens; ++a) {
        int ch = a / audio_per_ch;
        int pos = a % audio_per_ch;
        double pw = (ch == 0) ? w_grid.front() : w_grid.back();
        fill_row(idx++, static_cast<double>(text_tokens + pos), 0.0, pw);
    }
    for (int t = 0; t < t_lat; ++t)
        for (int h = 0; h < h_tok; ++h)
            for (int w = 0; w < w_tok; ++w)
                fill_row(idx++, t_grid[t], h_grid[h], w_grid[w]);
}

namespace {

inline float read_elem_f32(const TensorView* tv, std::size_t idx) noexcept {
    if (!tv) return 0.0f;
    switch (tv->dtype) {
        case Dtype::F32: return reinterpret_cast<const float*>(tv->data)[idx];
        case Dtype::BF16: return bf16_to_f32(reinterpret_cast<const bf16_t*>(tv->data)[idx]);
        case Dtype::F16: return fp16_to_f32(reinterpret_cast<const fp16_t*>(tv->data)[idx]);
        default: return 0.0f;
    }
}

void decode_vec_f32(const TensorView* tv, std::vector<float>& out, std::size_t n, float default_val = 1.0f) {
    out.assign(n, default_val);
    if (!tv || tv->numel() < n) return;
    if (tv->dtype == Dtype::F32) {
        std::memcpy(out.data(), tv->data, n * sizeof(float));
    } else if (tv->dtype == Dtype::BF16) {
        const auto* p = reinterpret_cast<const bf16_t*>(tv->data);
        for (std::size_t i = 0; i < n; ++i) out[i] = bf16_to_f32(p[i]);
    } else if (tv->dtype == Dtype::F16) {
        const auto* p = reinterpret_cast<const fp16_t*>(tv->data);
        for (std::size_t i = 0; i < n; ++i) out[i] = fp16_to_f32(p[i]);
    }
}

W4A8Weight to_w4a8_weight(const TelaW4A8LayerView& lv) {
    W4A8Weight w;
    w.q_weight = lv.q_weight->data;
    w.w_scale = reinterpret_cast<const fp16_t*>(lv.w_scale->data);
    w.lora_up = lv.lora_up ? reinterpret_cast<const bf16_t*>(lv.lora_up->data) : nullptr;
    w.lora_down = lv.lora_down ? reinterpret_cast<const bf16_t*>(lv.lora_down->data) : nullptr;
    w.smooth_scale = lv.smooth_scale ? reinterpret_cast<const bf16_t*>(lv.smooth_scale->data) : nullptr;
    w.N = lv.N;
    w.K = lv.K;
    w.group_size = lv.group_size;
    w.rank = lv.rank;
    w.use_hadamard = true;
    return w;
}

// Per-modality AdaLN RMSNorm:
//   y[m, d] = rms_norm(x[m, d]) * norm_w[d] * (1 + scale[mod_id, d]) + shift[mod_id, d]
// where mod_id in {0=VIDEO, 1=TEXT, 2=AUDIO, 3=COND(VIDEO@max(t_v,0.999))}
void apply_modality_adaln_norm(const float* x, float* out, int M, int D,
                               const std::vector<float>& norm_w,
                               const std::vector<int>& row_mod,
                               const std::vector<float>& adaln_4x6xD,
                               int param_offset_slot) { // 0 for MSA (shift=0,scale=1), 3 for MLP (shift=3,scale=4)
    ThreadPool::global().parallel_for(M, [&](int, int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* xr = x + static_cast<std::size_t>(m) * D;
            float* yr = out + static_cast<std::size_t>(m) * D;
            const int mid = row_mod[m];
            const float* shift = adaln_4x6xD.data() + (static_cast<std::size_t>(mid) * 6 + param_offset_slot) * D;
            const float* scale = adaln_4x6xD.data() + (static_cast<std::size_t>(mid) * 6 + param_offset_slot + 1) * D;

            float ss = 0.0f;
            for (int d = 0; d < D; ++d) ss += xr[d] * xr[d];
            const float inv = 1.0f / std::sqrt(ss / static_cast<float>(D) + 1e-6f);
            for (int d = 0; d < D; ++d) {
                yr[d] = (xr[d] * inv * norm_w[d]) * (1.0f + scale[d]) + shift[d];
            }
        }
    });
}

void apply_modality_gated_residual(float* hidden, const float* delta, int M, int D,
                                   const std::vector<int>& row_mod,
                                   const std::vector<float>& adaln_4x6xD,
                                   int gate_slot) { // 2 for gate_msa, 5 for gate_mlp
    ThreadPool::global().parallel_for(M, [&](int, int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            float* hr = hidden + static_cast<std::size_t>(m) * D;
            const float* dr = delta + static_cast<std::size_t>(m) * D;
            const int mid = row_mod[m];
            const float* gate = adaln_4x6xD.data() + (static_cast<std::size_t>(mid) * 6 + gate_slot) * D;
            for (int d = 0; d < D; ++d) {
                hr[d] += dr[d] * gate[d];
            }
        }
    });
}

void apply_qk_norm_and_rope(float* qk, int heads, int seq_len, int head_dim,
                            const TensorView* norm_w,
                            const std::vector<float>& cos96, const std::vector<float>& sin96) {
    std::vector<float> nw;
    decode_vec_f32(norm_w, nw, static_cast<std::size_t>(head_dim), 1.0f);

    ThreadPool::global().parallel_for(heads, [&](int, int h0, int h1) {
        for (int h = h0; h < h1; ++h) {
            float* base = qk + static_cast<std::size_t>(h) * seq_len * head_dim;
            for (int t = 0; t < seq_len; ++t) {
                float* row = base + static_cast<std::size_t>(t) * head_dim;
                float ss = 0.0f;
                for (int d = 0; d < head_dim; ++d) ss += row[d] * row[d];
                const float inv = 1.0f / std::sqrt(ss / static_cast<float>(head_dim) + 1e-6f);
                for (int d = 0; d < head_dim; ++d) row[d] = row[d] * inv * nw[d];

                const float* c = cos96.data() + static_cast<std::size_t>(t) * kH3RopeRotDim;
                const float* s = sin96.data() + static_cast<std::size_t>(t) * kH3RopeRotDim;
                for (int j = 0; j < 48; ++j) {
                    const float x1 = row[j];
                    const float x2 = row[j + 48];
                    row[j] = x1 * c[j] - x2 * s[j];
                    row[j + 48] = x2 * c[j] + x1 * s[j];
                }
            }
        }
    });
}

} // namespace

const TensorView* H3StreamingDiT::find_tensor(const std::string& suffix) const {
    if (tgpu_) {
        if (const TensorView* tv = tgpu_->find(suffix)) return tv;
        return tgpu_->find("model.diffusion_model." + suffix);
    }
    if (!st_) return nullptr;
    if (st_->has(suffix)) return &st_->at(suffix);
    std::string alt = "model.diffusion_model." + suffix;
    if (st_->has(alt)) return &st_->at(alt);
    return nullptr;
}

const TensorView* H3StreamingDiT::find_adapter_tensor(const std::string& name) const {
    if (adapter_st_) {
        if (adapter_st_->has(name)) return &adapter_st_->at(name);
        std::string alt = "model.diffusion_model." + name;
        if (adapter_st_->has(alt)) return &adapter_st_->at(alt);
    }
    if (tgpu_) {
        if (const TensorView* tv = tgpu_->find(name)) return tv;
        return tgpu_->find("model.diffusion_model." + name);
    }
    return nullptr;
}

H3StreamingDiT::H3StreamingDiT(const std::string& safetensors_path, const std::string& adapter_path) {
    const bool is_tgpu_ext = (safetensors_path.size() >= 5 &&
        (safetensors_path.compare(safetensors_path.size() - 5, 5, ".asft") == 0 ||
         safetensors_path.compare(safetensors_path.size() - 5, 5, ".tgpu") == 0));
    if (is_tgpu_ext) {
        tgpu_ = std::make_unique<TgpuFile>(safetensors_path);
        is_ref2va_ = tgpu_->is_ref2va();
    } else {
        st_ = std::make_unique<SafetensorsFile>(safetensors_path);
        if (safetensors_path.find("ref2va") != std::string::npos) {
            is_ref2va_ = true;
        }
    }
    if (!adapter_path.empty()) {
        adapter_st_ = std::make_unique<SafetensorsFile>(adapter_path);
    }

    adaln_t_table_ = find_tensor("adaln_t_table");
    video_patch_w_ = find_tensor("video_patch_proj.weight");
    video_patch_b_ = find_tensor("video_patch_proj.bias");
    audio_patch_w_ = find_tensor("audio_patch_proj.weight");
    audio_patch_b_ = find_tensor("audio_patch_proj.bias");
    cond_proj_w_ = find_tensor("condition_proj.weight");
    cond_proj_b_ = find_tensor("condition_proj.bias");
    final_adaln_w_ = find_adapter_tensor("norm_out.linear.weight");
    if (!final_adaln_w_) final_adaln_w_ = find_tensor("final_layer.adaln_proj.linear.weight");
    final_adaln_b_ = find_adapter_tensor("norm_out.linear.bias");
    if (!final_adaln_b_) final_adaln_b_ = find_tensor("final_layer.adaln_proj.linear.bias");
    final_norm_w_ = find_adapter_tensor("norm_out.norm.weight");
    if (!final_norm_w_) final_norm_w_ = find_tensor("final_layer.norm.weight");
    final_vid_w_ = find_adapter_tensor("proj_out.weight");
    if (!final_vid_w_) final_vid_w_ = find_tensor("final_layer.video_out.weight");
    final_vid_b_ = find_adapter_tensor("proj_out.bias");
    if (!final_vid_b_) final_vid_b_ = find_tensor("final_layer.video_out.bias");
    final_aud_w_ = find_adapter_tensor("audio_proj_out.weight");
    if (!final_aud_w_) final_aud_w_ = find_tensor("final_layer.audio_out.weight");
    final_aud_b_ = find_adapter_tensor("audio_proj_out.bias");
    if (!final_aud_b_) final_aud_b_ = find_tensor("final_layer.audio_out.bias");
    vid_basis_a_ = find_adapter_tensor("proj_out.basis_proj.lora_A.weight");
    vid_basis_b_ = find_adapter_tensor("proj_out.basis_proj.lora_B.weight");
    aud_basis_a_ = find_adapter_tensor("audio_proj_out.basis_proj.lora_A.weight");
    aud_basis_b_ = find_adapter_tensor("audio_proj_out.basis_proj.lora_B.weight");

    const int max_blocks = tgpu_ ? tgpu_->num_layers() : kH3Layers;
    blocks_.reserve(max_blocks);
    for (int i = 0; i < max_blocks; ++i) {
        std::string pfx = "blocks." + std::to_string(i);
        std::string tpfx = "transformer_blocks." + std::to_string(i);
        BlockViews bv;
        if (!tgpu_) {
            bv.qkv = st_->inspect_w4a8_layer(pfx + ".attn.qkv_proj");
            bv.out_proj = st_->inspect_w4a8_layer(pfx + ".attn.out_proj");
            if (!bv.out_proj.valid()) bv.out_proj = st_->inspect_w4a8_layer(pfx + ".attn.o_proj");
            bv.fc1 = st_->inspect_w4a8_layer(pfx + ".mlp.fc1");
            if (!bv.fc1.valid()) bv.fc1 = st_->inspect_w4a8_layer(pfx + ".ffn.gate_up_proj");
            bv.fc2 = st_->inspect_w4a8_layer(pfx + ".mlp.fc2");
            if (!bv.fc2.valid()) bv.fc2 = st_->inspect_w4a8_layer(pfx + ".ffn.down_proj");
            if (!bv.qkv.valid() || !bv.out_proj.valid() || !bv.fc1.valid() || !bv.fc2.valid()) {
                break;
            }
        }

        bv.q_norm = find_tensor(pfx + ".attn.q_norm.weight");
        if (!bv.q_norm) bv.q_norm = find_tensor(pfx + ".attn.norm_q.weight");
        bv.k_norm = find_tensor(pfx + ".attn.k_norm.weight");
        if (!bv.k_norm) bv.k_norm = find_tensor(pfx + ".attn.norm_k.weight");
        bv.norm1 = find_tensor(pfx + ".norm1.weight");
        bv.norm2 = find_tensor(pfx + ".norm2.weight");
        bv.adaln_w = find_adapter_tensor(tpfx + ".adaln_proj.linear.weight");
        if (!bv.adaln_w) bv.adaln_w = find_tensor(pfx + ".adaln_proj.linear.weight");
        bv.adaln_b = find_adapter_tensor(tpfx + ".adaln_proj.linear.bias");
        if (!bv.adaln_b) bv.adaln_b = find_tensor(pfx + ".adaln_proj.linear.bias");

        // Runtime :branch LoRA overlays (pi-H3 1.5 2/4-step & AnyFlow2 4-step Ref2VA)
        bv.qkv_lora_a = find_adapter_tensor(tpfx + ".attn.qkv_proj.lora_A.weight");
        bv.qkv_lora_b = find_adapter_tensor(tpfx + ".attn.qkv_proj.lora_B.weight");
        bv.q_lora_a = find_adapter_tensor(tpfx + ".attn.to_q.lora_A.weight");
        bv.q_lora_b = find_adapter_tensor(tpfx + ".attn.to_q.lora_B.weight");
        bv.k_lora_a = find_adapter_tensor(tpfx + ".attn.to_k.lora_A.weight");
        bv.k_lora_b = find_adapter_tensor(tpfx + ".attn.to_k.lora_B.weight");
        bv.v_lora_a = find_adapter_tensor(tpfx + ".attn.to_v.lora_A.weight");
        bv.v_lora_b = find_adapter_tensor(tpfx + ".attn.to_v.lora_B.weight");
        bv.out_lora_a = find_adapter_tensor(tpfx + ".attn.to_out.0.lora_A.weight");
        bv.out_lora_b = find_adapter_tensor(tpfx + ".attn.to_out.0.lora_B.weight");
        bv.fc1_lora_a = find_adapter_tensor(tpfx + ".ff.net.0.proj.lora_A.weight");
        bv.fc1_lora_b = find_adapter_tensor(tpfx + ".ff.net.0.proj.lora_B.weight");
        bv.fc2_lora_a = find_adapter_tensor(tpfx + ".ff.net.2.lora_A.weight");
        bv.fc2_lora_b = find_adapter_tensor(tpfx + ".ff.net.2.lora_B.weight");
        // Full FP16/BF16 weight overlays (pi-H3 DWD blocks 46..49)
        bv.out_proj_overlay = find_adapter_tensor(tpfx + ".attn.to_out.0.weight");
        bv.fc1_overlay = find_adapter_tensor(tpfx + ".ff.net.0.proj.weight");
        bv.fc2_overlay = find_adapter_tensor(tpfx + ".ff.net.2.weight");

        std::size_t lo = static_cast<std::size_t>(-1), hi = 0;
        auto track = [&](const TensorView* tv) {
            if (!tv) return;
            lo = std::min(lo, tv->file_offset);
            hi = std::max(hi, tv->file_offset + tv->bytes);
        };
        for (const auto* lv : {&bv.qkv, &bv.out_proj, &bv.fc1, &bv.fc2}) {
            track(lv->q_weight);
            track(lv->w_scale);
            track(lv->lora_up);
            track(lv->lora_down);
            track(lv->smooth_scale);
        }
        track(bv.adaln_w);
        track(bv.adaln_b);
        bv.file_begin = (lo < hi) ? lo : 0;
        bv.file_end = (lo < hi) ? hi : 0;
        blocks_.push_back(bv);
    }

    num_layers_ = static_cast<int>(blocks_.size());
    valid_ = (num_layers_ > 0);
}

void H3StreamingDiT::lookup_final_t_emb(int steps, float out[8]) const noexcept {
    for (int j = 0; j < 8; ++j) out[j] = 0.0f;
    if (!adaln_t_table_) return;
    const int s = (steps <= 2) ? 2 : 4;
    const double final_scale = (vid_basis_a_ != nullptr) ? 0.6 : 0.5;
    const double end_t = final_scale / (static_cast<double>(s - 1) + final_scale);
    const float sigma_last = h3_flow_shift(static_cast<float>(end_t), 12.0f);
    const float t_v = 1.0f - sigma_last;
    const float pos = std::max(0.0f, std::min(1024.0f, t_v * 1024.0f));
    const int i0 = static_cast<int>(std::floor(pos)), i1 = std::min(1024, i0 + 1);
    const float frac = pos - static_cast<float>(i0);
    const float* tbl = reinterpret_cast<const float*>(adaln_t_table_->data);
    for (int j = 0; j < 8; ++j) out[j] = tbl[i0 * 8 + j] * (1.0f - frac) + tbl[i1 * 8 + j] * frac;
}

void H3StreamingDiT::compute_adaln_mod(const BlockViews& blk, float t_val, std::vector<float>& mod_out) const {
    const std::size_t out_n = static_cast<std::size_t>(3) * 6 * kH3Hidden; // 96768
    mod_out.assign(out_n, 0.0f);
    if (!adaln_t_table_ || !blk.adaln_w) return;

    // Lookup t_vec[8] from adaln_t_table [1025, 8] with linear interpolation
    const float pos = std::max(0.0f, std::min(1024.0f, t_val * 1024.0f));
    const int i0 = static_cast<int>(std::floor(pos));
    const int i1 = std::min(1024, i0 + 1);
    const float frac = pos - static_cast<float>(i0);
    const float* tbl = reinterpret_cast<const float*>(adaln_t_table_->data);
    float tv[8];
    for (int j = 0; j < 8; ++j) {
        tv[j] = tbl[i0 * 8 + j] * (1.0f - frac) + tbl[i1 * 8 + j] * frac;
    }

    // mod[r] = dot(adaln_w[r, 0..7], tv[0..7]) + adaln_b[r] (supports both BF16 base & F16 adapter!)
    const std::size_t n_rows = std::min(out_n, static_cast<std::size_t>(blk.adaln_w->shape[0]));
    for (std::size_t r = 0; r < n_rows; ++r) {
        float acc = blk.adaln_b ? read_elem_f32(blk.adaln_b, r) : 0.0f;
        const std::size_t off = r * 8;
        if (blk.adaln_w->dtype == Dtype::BF16) {
            const auto* wr = reinterpret_cast<const bf16_t*>(blk.adaln_w->data) + off;
            for (int j = 0; j < 8; ++j) acc += bf16_to_f32(wr[j]) * tv[j];
        } else if (blk.adaln_w->dtype == Dtype::F16) {
            const auto* wr = reinterpret_cast<const fp16_t*>(blk.adaln_w->data) + off;
            for (int j = 0; j < 8; ++j) acc += fp16_to_f32(wr[j]) * tv[j];
        } else {
            for (int j = 0; j < 8; ++j) acc += read_elem_f32(blk.adaln_w, off + j) * tv[j];
        }
        mod_out[r] = acc;
    }
}

namespace {
inline float dot_f32_f16(const float* a, const fp16_t* b, int K) noexcept {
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

inline float dot_f32_bf16(const float* a, const bf16_t* b, int K) noexcept {
#if defined(__aarch64__)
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
} // namespace

void H3StreamingDiT::run_dense_proj(const float* x, int M, int K, const TensorView* w, const TensorView* b, float* y) const {
    if (!w || w->shape.size() != 2) return;
    const int N = static_cast<int>(w->shape[0]);
    std::vector<float> bias_f32;
    if (b) decode_vec_f32(b, bias_f32, static_cast<std::size_t>(N), 0.0f);
    // 4-row tiled parallel over N: reads each FP16/BF16 weight row once per 4 activation rows (4x less DRAM traffic!)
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
                    const float bv = b ? bias_f32[n] : 0.0f;
                    const fp16_t* wr = wp + static_cast<std::size_t>(n) * K;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    const __fp16* bp = reinterpret_cast<const __fp16*>(wr);
                    if (mb == 4) {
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
                        y[static_cast<std::size_t>(m + i) * N + n] = bv + dot_f32_f16(x + static_cast<std::size_t>(m + i) * K, wr, K);
                }
            }
        } else if (w->dtype == Dtype::BF16) {
            const auto* wp = reinterpret_cast<const bf16_t*>(w->data);
            for (int m = 0; m < M; ++m) {
                const float* xr = x + static_cast<std::size_t>(m) * K;
                for (int n = n0; n < n1; ++n) {
                    y[static_cast<std::size_t>(m) * N + n] = (b ? bias_f32[n] : 0.0f) + dot_f32_bf16(xr, wp + static_cast<std::size_t>(n) * K, K);
                }
            }
        } else {
            for (int m = 0; m < M; ++m) {
                const float* xr = x + static_cast<std::size_t>(m) * K;
                for (int n = n0; n < n1; ++n) {
                    float acc = b ? bias_f32[n] : 0.0f;
                    const std::size_t w_off = static_cast<std::size_t>(n) * K;
                    for (int k = 0; k < K; ++k) acc += xr[k] * read_elem_f32(w, w_off + k);
                    y[static_cast<std::size_t>(m) * N + n] = acc;
                }
            }
        }
    });
}

void H3StreamingDiT::run_dense_swiglu_swapped(const float* x, int M, int K, const TensorView* w, float* y) const {
    if (!w || w->shape.size() != 2) return;
    const int H = static_cast<int>(w->shape[0]) / 2;
    // Diffusers .ff.net.0.proj.weight has [up (0..H-1), gate (H..2H-1)]; SwiGLU = silu(gate) * up
    // 4-row tiled parallel over H (4x less DRAM traffic!)
    ThreadPool::global().parallel_for(H, [&](int, int n0, int n1) {
        if (w->dtype == Dtype::F16) {
            const auto* wp = reinterpret_cast<const fp16_t*>(w->data);
            for (int m = 0; m < M; m += 4) {
                const int mb = std::min(4, M - m);
                const float* x0 = x + static_cast<std::size_t>(m) * K;
                const float* x1 = (mb > 1) ? x0 + K : x0;
                const float* x2 = (mb > 2) ? x1 + K : x0;
                const float* x3 = (mb > 3) ? x2 + K : x0;
                for (int n = n0; n < n1; ++n) {
                    const fp16_t* wu = wp + static_cast<std::size_t>(n) * K;
                    const fp16_t* wg = wp + static_cast<std::size_t>(n + H) * K;
#if defined(__aarch64__) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
                    if (mb == 4) {
                        const __fp16* bpu = reinterpret_cast<const __fp16*>(wu);
                        const __fp16* bpg = reinterpret_cast<const __fp16*>(wg);
                        float32x4_t u0 = vdupq_n_f32(0.0f), u1 = vdupq_n_f32(0.0f), u2 = vdupq_n_f32(0.0f), u3 = vdupq_n_f32(0.0f);
                        float32x4_t g0 = vdupq_n_f32(0.0f), g1 = vdupq_n_f32(0.0f), g2 = vdupq_n_f32(0.0f), g3 = vdupq_n_f32(0.0f);
                        int k = 0;
                        for (; k + 8 <= K; k += 8) {
                            float16x8_t wuv = vld1q_f16(bpu + k);
                            float32x4_t wul = vcvt_f32_f16(vget_low_f16(wuv)), wuh = vcvt_f32_f16(vget_high_f16(wuv));
                            float16x8_t wgv = vld1q_f16(bpg + k);
                            float32x4_t wgl = vcvt_f32_f16(vget_low_f16(wgv)), wgh = vcvt_f32_f16(vget_high_f16(wgv));
                            float32x4_t x0l = vld1q_f32(x0 + k), x0h = vld1q_f32(x0 + k + 4);
                            float32x4_t x1l = vld1q_f32(x1 + k), x1h = vld1q_f32(x1 + k + 4);
                            float32x4_t x2l = vld1q_f32(x2 + k), x2h = vld1q_f32(x2 + k + 4);
                            float32x4_t x3l = vld1q_f32(x3 + k), x3h = vld1q_f32(x3 + k + 4);
                            u0 = vfmaq_f32(u0, x0l, wul); u0 = vfmaq_f32(u0, x0h, wuh);
                            u1 = vfmaq_f32(u1, x1l, wul); u1 = vfmaq_f32(u1, x1h, wuh);
                            u2 = vfmaq_f32(u2, x2l, wul); u2 = vfmaq_f32(u2, x2h, wuh);
                            u3 = vfmaq_f32(u3, x3l, wul); u3 = vfmaq_f32(u3, x3h, wuh);
                            g0 = vfmaq_f32(g0, x0l, wgl); g0 = vfmaq_f32(g0, x0h, wgh);
                            g1 = vfmaq_f32(g1, x1l, wgl); g1 = vfmaq_f32(g1, x1h, wgh);
                            g2 = vfmaq_f32(g2, x2l, wgl); g2 = vfmaq_f32(g2, x2h, wgh);
                            g3 = vfmaq_f32(g3, x3l, wgl); g3 = vfmaq_f32(g3, x3h, wgh);
                        }
                        float su[4] = {vaddvq_f32(u0), vaddvq_f32(u1), vaddvq_f32(u2), vaddvq_f32(u3)};
                        float sg[4] = {vaddvq_f32(g0), vaddvq_f32(g1), vaddvq_f32(g2), vaddvq_f32(g3)};
                        for (; k < K; ++k) {
                            const float wf_u = static_cast<float>(bpu[k]), wf_g = static_cast<float>(bpg[k]);
                            su[0] += x0[k] * wf_u; su[1] += x1[k] * wf_u; su[2] += x2[k] * wf_u; su[3] += x3[k] * wf_u;
                            sg[0] += x0[k] * wf_g; sg[1] += x1[k] * wf_g; sg[2] += x2[k] * wf_g; sg[3] += x3[k] * wf_g;
                        }
                        for (int i = 0; i < 4; ++i)
                            y[static_cast<std::size_t>(m + i) * H + n] = safe_silu(sg[i]) * su[i];
                        continue;
                    }
#endif
                    for (int i = 0; i < mb; ++i) {
                        const float* xr = x + static_cast<std::size_t>(m + i) * K;
                        const float up = dot_f32_f16(xr, wu, K);
                        const float gate = dot_f32_f16(xr, wg, K);
                        y[static_cast<std::size_t>(m + i) * H + n] = safe_silu(gate) * up;
                    }
                }
            }
        } else {
            for (int m = 0; m < M; ++m) {
                const float* xr = x + static_cast<std::size_t>(m) * K;
                for (int n = n0; n < n1; ++n) {
                    float up = 0.0f, gate = 0.0f;
                    if (w->dtype == Dtype::BF16) {
                        const auto* wp = reinterpret_cast<const bf16_t*>(w->data);
                        up = dot_f32_bf16(xr, wp + static_cast<std::size_t>(n) * K, K);
                        gate = dot_f32_bf16(xr, wp + static_cast<std::size_t>(n + H) * K, K);
                    } else {
                        const std::size_t u_off = static_cast<std::size_t>(n) * K;
                        const std::size_t g_off = static_cast<std::size_t>(n + H) * K;
                        for (int k = 0; k < K; ++k) {
                            up += xr[k] * read_elem_f32(w, u_off + k);
                            gate += xr[k] * read_elem_f32(w, g_off + k);
                        }
                    }
                    y[static_cast<std::size_t>(m) * H + n] = safe_silu(gate) * up;
                }
            }
        }
    });
}

void H3StreamingDiT::add_lora_branch(const float* x, int M, int K,
                                     const TensorView* lora_a, const TensorView* lora_b,
                                     float* y, int y_stride, int y_col_offset, bool swap_halves) const {
    if (!lora_a || !lora_b || lora_a->shape.size() != 2 || lora_b->shape.size() != 2) return;
    const int R = static_cast<int>(lora_a->shape[0]);
    const int N = static_cast<int>(lora_b->shape[0]);
    const int H = N / 2;
    const int stride = (y_stride > 0) ? y_stride : N;
    std::vector<float> mid(static_cast<std::size_t>(M) * R, 0.0f);
    run_dense_proj(x, M, K, lora_a, nullptr, mid.data());
    // NEON F16/BF16 GEMM: y[M, y_col_offset + dst_n] += mid[M, R] @ lora_b^T[R, N]
    // Note: Diffusers .ff.net.0.proj is [up, gate] while Tela .mlp.fc1 is [gate, up] (swap_halves=true, lora_policy.cpp:41)!
    ThreadPool::global().parallel_for(N, [&](int, int n0, int n1) {
        if (lora_b->dtype == Dtype::F16) {
            const auto* bp_base = reinterpret_cast<const fp16_t*>(lora_b->data);
            for (int n = n0; n < n1; ++n) {
                const int dst_n = swap_halves ? ((n < H) ? (n + H) : (n - H)) : n;
                const fp16_t* bn = bp_base + static_cast<std::size_t>(n) * R;
                for (int m = 0; m < M; ++m) {
                    y[static_cast<std::size_t>(m) * stride + y_col_offset + dst_n] +=
                        dot_f32_f16(mid.data() + static_cast<std::size_t>(m) * R, bn, R);
                }
            }
        } else if (lora_b->dtype == Dtype::BF16) {
            const auto* bp_base = reinterpret_cast<const bf16_t*>(lora_b->data);
            for (int n = n0; n < n1; ++n) {
                const int dst_n = swap_halves ? ((n < H) ? (n + H) : (n - H)) : n;
                const bf16_t* bn = bp_base + static_cast<std::size_t>(n) * R;
                for (int m = 0; m < M; ++m) {
                    y[static_cast<std::size_t>(m) * stride + y_col_offset + dst_n] +=
                        dot_f32_bf16(mid.data() + static_cast<std::size_t>(m) * R, bn, R);
                }
            }
        } else {
            for (int n = n0; n < n1; ++n) {
                const int dst_n = swap_halves ? ((n < H) ? (n + H) : (n - H)) : n;
                const std::size_t off = static_cast<std::size_t>(n) * R;
                for (int m = 0; m < M; ++m) {
                    const float* mr = mid.data() + static_cast<std::size_t>(m) * R;
                    float acc = 0.0f;
                    for (int r = 0; r < R; ++r) acc += mr[r] * read_elem_f32(lora_b, off + r);
                    y[static_cast<std::size_t>(m) * stride + y_col_offset + dst_n] += acc;
                }
            }
        }
    });
}

void H3StreamingDiT::add_horizon_basis_branch(const float* x, int M, int K, int out_dim,
                                              const TensorView* basis_a, const TensorView* basis_b,
                                              float sigma_cur, float sigma_next, float shift, float* y) const {
    if (!basis_a || !basis_b || basis_a->shape.size() != 2 || basis_b->shape.size() != 2) return;
    const int R = static_cast<int>(basis_a->shape[0]);
    const int total_rows = static_cast<int>(basis_b->shape[0]);
    if (total_rows % out_dim != 0) return;
    const int count = total_rows / out_dim;

    auto raw_time = [](double s, double sh) { return s / (sh - (sh - 1.0) * s); };
    auto seg_int = [](double l, double r, double slope, double vl, double sh, double k) {
        const double len = r - l;
        if (!(len > 0.0)) return 0.0;
        const double zl = 1.0 + k * (1.0 - l), zr = zl - k * len;
        const double mass = (sh * len) / (zl * zr), beta = (k * len) / zl;
        const double f = std::abs(beta) < 1e-3
                             ? 0.5 + beta * (1.0 / 6.0 + beta * (1.0 / 12.0 + beta * (1.0 / 20.0)))
                             : (beta + (1.0 - beta) * std::log(1.0 - beta)) / (beta * beta);
        return mass * (vl + slope * len * f);
    };
    const double s_cur = std::clamp(static_cast<double>(sigma_cur), 0.0, 1.0);
    const double s_next = std::clamp(static_cast<double>(sigma_next), 0.0, s_cur);
    const double sh = static_cast<double>(shift);
    const double u0 = std::clamp(1.0 - raw_time(s_cur, sh), 0.0, 1.0);
    const double u1 = std::clamp(1.0 - raw_time(s_next, sh), u0, 1.0);
    std::vector<float> c(static_cast<std::size_t>(count), 0.0f);
    if (count == 1) {
        c[0] = 1.0f;
    } else {
        const double h = 1.0 / static_cast<double>(count - 1), inv_h = 1.0 / h;
        if (u1 - u0 < 1e-6) {
            for (int i = 0; i < count; ++i)
                c[i] = static_cast<float>(std::max(0.0, 1.0 - std::abs(u0 - i * h) * inv_h));
        } else {
            const double k = sh - 1.0;
            const double delta = (sh * (u1 - u0)) / ((1.0 + k * (1.0 - u0)) * (1.0 + k * (1.0 - u1)));
            for (int i = 0; i < count; ++i) {
                const double mu = i * h;
                const double lp = std::max(u0, mu - h), rp = std::min(u1, mu);
                const double lm = std::max(u0, mu), rm = std::min(u1, mu + h);
                c[i] = static_cast<float>((seg_int(lp, rp, inv_h, 1.0 + (lp - mu) * inv_h, sh, k) +
                                           seg_int(lm, rm, -inv_h, 1.0 - (lm - mu) * inv_h, sh, k)) / delta);
            }
        }
    }

    // Blend B_eff[out_dim, R] = sum_k c[k] * basis_b[k * out_dim .. (k+1)*out_dim, R]
    std::vector<float> b_eff(static_cast<std::size_t>(out_dim) * R, 0.0f);
    for (int k = 0; k < count; ++k) {
        if (std::abs(c[k]) < 1e-7f) continue;
        const float ck = c[k];
        const std::size_t base = static_cast<std::size_t>(k) * out_dim * R;
        for (std::size_t i = 0; i < b_eff.size(); ++i) {
            b_eff[i] += ck * read_elem_f32(basis_b, base + i);
        }
    }

    std::vector<float> mid(static_cast<std::size_t>(M) * R, 0.0f);
    run_dense_proj(x, M, K, basis_a, nullptr, mid.data());
    ThreadPool::global().parallel_for(M, [&](int, int m0, int m1) {
        for (int m = m0; m < m1; ++m) {
            const float* mr = mid.data() + static_cast<std::size_t>(m) * R;
            float* yr = y + static_cast<std::size_t>(m) * out_dim;
            for (int n = 0; n < out_dim; ++n) {
                const float* bn = b_eff.data() + static_cast<std::size_t>(n) * R;
                float acc = 0.0f;
                for (int r = 0; r < R; ++r) acc += mr[r] * bn[r];
                yr[n] += acc;
            }
        }
    });
}

void H3StreamingDiT::run_linear(const H3RunConfig& cfg, const float* x, int M,
                                const TelaW4A8LayerView& lv, float* y,
                                const TensorView* lora_a, const TensorView* lora_b,
                                bool swap_lora_halves) const {
    W4A8Weight w = to_w4a8_weight(lv);
    CodedActivation coded;
    quantize_activations_w4a8(x, M, lv.K, w, coded);

    bool done = false;
    if (cfg.backend == ComputeBackend::OpenCL && OpenCLRuntime::global().available()) {
        done = w4a8_gemm_opencl(coded, w, y);
    } else if (cfg.backend == ComputeBackend::HybridHetero && M >= 64 && OpenCLRuntime::global().available()) {
        const int m_cpu = (M * 65) / 100;
        const int m_gpu = M - m_cpu;
        const int groups = lv.K / lv.group_size;

        CodedActivation c_cpu, c_gpu;
        c_cpu.M = m_cpu; c_cpu.K = lv.K; c_cpu.group_size = lv.group_size; c_cpu.rank = coded.rank;
        c_cpu.q_x.assign(coded.q_x.begin(), coded.q_x.begin() + static_cast<std::size_t>(m_cpu) * lv.K);
        c_cpu.s_x.assign(coded.s_x.begin(), coded.s_x.begin() + static_cast<std::size_t>(m_cpu) * groups);
        if (coded.rank > 0) c_cpu.lora_t.assign(coded.lora_t.begin(), coded.lora_t.begin() + static_cast<std::size_t>(m_cpu) * coded.rank);

        c_gpu.M = m_gpu; c_gpu.K = lv.K; c_gpu.group_size = lv.group_size; c_gpu.rank = coded.rank;
        c_gpu.q_x.assign(coded.q_x.begin() + static_cast<std::size_t>(m_cpu) * lv.K, coded.q_x.end());
        c_gpu.s_x.assign(coded.s_x.begin() + static_cast<std::size_t>(m_cpu) * groups, coded.s_x.end());
        if (coded.rank > 0) c_gpu.lora_t.assign(coded.lora_t.begin() + static_cast<std::size_t>(m_cpu) * coded.rank, coded.lora_t.end());

        bool gpu_ok = false;
        std::thread gpu_thr([&] {
            gpu_ok = w4a8_gemm_opencl(c_gpu, w, y + static_cast<std::size_t>(m_cpu) * lv.N);
        });
        w4a8_gemm_neon(c_cpu, w, y);
        gpu_thr.join();
        if (!gpu_ok) {
            w4a8_gemm_neon(c_gpu, w, y + static_cast<std::size_t>(m_cpu) * lv.N);
        }
        done = true;
    }

    if (!done) {
        w4a8_gemm_neon(coded, w, y);
    }
    if (lora_a && lora_b) {
        add_lora_branch(x, M, lv.K, lora_a, lora_b, y, 0, 0, swap_lora_halves);
    }
}

void H3StreamingDiT::run_swiglu(const H3RunConfig& cfg, const float* x, int M,
                                const TelaW4A8LayerView& lv, float* y,
                                const TensorView* lora_a, const TensorView* lora_b) const {
    if (lora_a && lora_b) {
        // Compute full gate_up + LoRA branch (swapping Diffusers [up,gate] -> Tela [gate,up]!) before SwiGLU
        std::vector<float> full_gu(static_cast<std::size_t>(M) * lv.N);
        run_linear(cfg, x, M, lv, full_gu.data(), lora_a, lora_b, /*swap_lora_halves=*/true);
        const int H = lv.N / 2;
        ThreadPool::global().parallel_for(M, [&](int, int m0, int m1) {
            for (int m = m0; m < m1; ++m) {
                const float* sr = full_gu.data() + static_cast<std::size_t>(m) * lv.N;
                float* dr = y + static_cast<std::size_t>(m) * H;
                for (int h = 0; h < H; ++h) {
                    const float g = sr[h];
                    dr[h] = safe_silu(g) * sr[h + H];
                }
            }
        });
        return;
    }
    W4A8Weight w = to_w4a8_weight(lv);
    CodedActivation coded;
    quantize_activations_w4a8(x, M, lv.K, w, coded);
    if (cfg.backend == ComputeBackend::OpenCL && OpenCLRuntime::global().available()) {
        if (w4a8_swiglu_opencl(coded, w, y)) return;
    }
    w4a8_swiglu_neon(coded, w, y);
}

bool H3StreamingDiT::denoise(const H3RunConfig& cfg,
                             const std::vector<float>& text_embeds, int text_len,
                             const std::vector<float>& cond_latents, const std::vector<int>& cond_frame_indices,
                             std::vector<float>& final_video_features,
                             std::vector<float>& final_video_latent,
                             std::vector<float>& final_audio_latent,
                             H3ProgressCallback progress_cb) {
    if (!valid_) return false;

    const int aligned_frames = align_h3_frames(cfg.frames);
    const int t_lat = h3_video_latent_t(aligned_frames);
    const int full_h_tok = (cfg.height / 16) / 2;
    const int full_w_tok = (cfg.width / 16) / 2;
    const int full_video_tokens = t_lat * full_h_tok * full_w_tok;
    const int audio_tokens = cfg.enable_audio ? (2 * std::max(1, static_cast<int>(std::lround((aligned_frames / 24.0) * 40.0)))) : 0;
    const int steps = std::max(1, cfg.steps);

    // CodecOPSD / PCRG reference-token pruning only when multi-reference (>=2 ref frames) Ref2VA is active;
    // single-frame I2VA & single-ref Ref2VA must preserve 100% of spatial condition tokens & 3D MMRoPE alignment.
    std::vector<float> full_cond_latents = cond_latents;
    int full_cond_tokens = static_cast<int>(cond_frame_indices.size()) * full_h_tok * full_w_tok;
    bool pcrg_pruned = false;
    if (cfg.enable_codecopsd && !cond_latents.empty() && cond_frame_indices.size() >= 2 &&
        cfg.variant == ModelVariant::Ref2VA_4Step) {
        auto pcrg = codecopsd_pcrg_assign(cond_latents.data(), static_cast<int>(cond_frame_indices.size()),
                                          full_h_tok, full_w_tok, kH3VideoPatchDim, cfg.pcrg_rho, cfg.pcrg_sigma);
        full_cond_tokens = static_cast<int>(pcrg.kept_indices.size());
        full_cond_latents.resize(static_cast<std::size_t>(full_cond_tokens) * kH3VideoPatchDim);
        for (int i = 0; i < full_cond_tokens; ++i) {
            std::memcpy(full_cond_latents.data() + static_cast<std::size_t>(i) * kH3VideoPatchDim,
                        cond_latents.data() + static_cast<std::size_t>(pcrg.kept_indices[i]) * kH3VideoPatchDim,
                        kH3VideoPatchDim * sizeof(float));
        }
        pcrg_pruned = true;
    }

    // Spectral Tracing coarse-to-fine stage plan (disabled if multi-ref PCRG pruned cond tokens)
    const SpectralMode effective_spectral = pcrg_pruned ? SpectralMode::Off : cfg.spectral;
    const auto spectral_stages = plan_spectral_stages(effective_spectral, steps, full_h_tok, full_w_tok,
                                                      cfg.step_cache == StepCacheMode::LiteCa);
    if (effective_spectral != SpectralMode::Off &&
        (spectral_stages[0].h_tok != full_h_tok || spectral_stages[0].w_tok != full_w_tok)) {
        std::printf("[Spectral] Enabled (%s): coarse %dx%d tok (%.0f%% tokens) -> full %dx%d tok\n",
                    effective_spectral == SpectralMode::Speed ? "speed" : "on",
                    spectral_stages[0].w_tok, spectral_stages[0].h_tok,
                    100.0 * static_cast<double>(spectral_stages[0].h_tok * spectral_stages[0].w_tok) /
                        static_cast<double>(full_h_tok * full_w_tok),
                    full_w_tok, full_h_tok);
    }

    // Exact Tela shifted_schedule (sampler.cu:389): AnyFlow 2.0 uses final_step_scale=0.6, pi-H3 uses 0.5
    const double final_scale = (vid_basis_a_ != nullptr) ? 0.6 : 0.5;
    const double end_t = final_scale / (static_cast<double>(std::max(1, steps - 1)) + final_scale);

    // Initialize full-resolution video & audio Gaussian noise latents
    std::vector<float> eps_full(static_cast<std::size_t>(full_video_tokens) * kH3VideoPatchDim);
    std::vector<float> audio_latent(static_cast<std::size_t>(std::max(1, audio_tokens)) * kH3AudioDim);
    std::mt19937 rng(cfg.seed >= 0 ? static_cast<std::uint32_t>(cfg.seed) : 42u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (float& v : eps_full) v = nd(rng);
    for (float& a : audio_latent) a = nd(rng);

    std::vector<float> video_latent;
    if (spectral_stages[0].h_tok != full_h_tok || spectral_stages[0].w_tok != full_w_tok) {
        shrink_video_latent_dct(eps_full.data(), t_lat, full_h_tok, full_w_tok,
                                spectral_stages[0].h_tok, spectral_stages[0].w_tok,
                                /*preserve_signal_amplitude=*/false, video_latent);
    } else {
        video_latent = eps_full;
    }

    StepCacheState step_cache;
    step_cache.mode = cfg.step_cache;
    step_cache.tea_rel_l1_thresh = cfg.tea_rel_l1_thresh;
    step_cache.taylor_alpha = cfg.taylor_alpha;

    int prev_h_tok = -1, prev_w_tok = -1;
    int cur_h_tok = full_h_tok, cur_w_tok = full_w_tok;
    int video_tokens = full_video_tokens;
    int cond_tokens = full_cond_tokens;
    int total_tokens = 0;
    std::size_t audio_row_start = 0;
    std::size_t video_row_start = 0;
    std::vector<float> active_cond_latents;
    std::vector<int> row_mod;
    std::vector<float> cos96, sin96;
    std::vector<float> hidden_fp32, norm_buf;
    AttentionConfig attn_cfg = cfg.attn;

    for (int step = 0; step < steps; ++step) {
        const auto& stg = spectral_stages[static_cast<std::size_t>(step)];
        cur_h_tok = stg.h_tok;
        cur_w_tok = stg.w_tok;

        if (cur_h_tok != prev_h_tok || cur_w_tok != prev_w_tok) {
            video_tokens = t_lat * cur_h_tok * cur_w_tok;
            if (!pcrg_pruned && !full_cond_latents.empty() && !cond_frame_indices.empty()) {
                cond_tokens = static_cast<int>(cond_frame_indices.size()) * cur_h_tok * cur_w_tok;
                if (cur_h_tok != full_h_tok || cur_w_tok != full_w_tok) {
                    shrink_video_latent_dct(full_cond_latents.data(), static_cast<int>(cond_frame_indices.size()),
                                            full_h_tok, full_w_tok, cur_h_tok, cur_w_tok,
                                            /*preserve_signal_amplitude=*/true, active_cond_latents);
                } else {
                    active_cond_latents = full_cond_latents;
                }
            } else {
                cond_tokens = full_cond_tokens;
                active_cond_latents = full_cond_latents;
            }
            total_tokens = text_len + cond_tokens + audio_tokens + video_tokens;
            audio_row_start = static_cast<std::size_t>(text_len + cond_tokens);
            video_row_start = static_cast<std::size_t>(text_len + cond_tokens + audio_tokens);
            attn_cfg.dense_prefix_tokens = text_len + cond_tokens + audio_tokens;

            row_mod.assign(static_cast<std::size_t>(total_tokens), 0);
            for (int i = 0; i < text_len; ++i) row_mod[i] = 1;
            for (int i = 0; i < cond_tokens; ++i) row_mod[text_len + i] = 3;
            for (int i = 0; i < audio_tokens; ++i) row_mod[text_len + cond_tokens + i] = 2;
            for (int i = 0; i < video_tokens; ++i) row_mod[text_len + cond_tokens + audio_tokens + i] = 0;

            compute_h3_mmrope(t_lat, cur_h_tok, cur_w_tok, audio_tokens, text_len, cond_frame_indices, cos96, sin96);
            hidden_fp32.assign(static_cast<std::size_t>(total_tokens) * kH3Hidden, 0.0f);
            norm_buf.assign(static_cast<std::size_t>(total_tokens) * kH3Hidden, 0.0f);

            if (prev_h_tok != -1) {
                step_cache.reset();
            }
            prev_h_tok = cur_h_tok;
            prev_w_tok = cur_w_tok;
        }

        const float raw_t = (steps == 1) ? 1.0f : static_cast<float>(1.0 + (end_t - 1.0) * (static_cast<double>(step) / (steps - 1)));
        const float next_raw_t = (step == steps - 1) ? 0.0f : static_cast<float>(1.0 + (end_t - 1.0) * (static_cast<double>(step + 1) / (steps - 1)));
        // Tela plan/make.cpp:164 — Step 0 warmup is always dense even on long sequences!
        attn_cfg.force_dense = (step < std::max(1, static_cast<int>(std::ceil(steps * 0.2f))));
        const float sigma_v_full = h3_flow_shift(raw_t, 12.0f);
        const float sigma_v_next_full = h3_flow_shift(next_raw_t, 12.0f);
        const bool next_grows = (step + 1 < steps) &&
                                (spectral_stages[static_cast<std::size_t>(step + 1)].h_tok != cur_h_tok ||
                                 spectral_stages[static_cast<std::size_t>(step + 1)].w_tok != cur_w_tok);
        const float sigma_v = (stg.area_ratio_to_full > 1.001f)
                                  ? spectral_align_sigma(sigma_v_full, 1.0f / stg.area_ratio_to_full)
                                  : sigma_v_full;
        const float sigma_v_next = (!next_grows && stg.area_ratio_to_full > 1.001f)
                                       ? spectral_align_sigma(sigma_v_next_full, 1.0f / stg.area_ratio_to_full)
                                       : sigma_v_next_full;
        const float dt_v = sigma_v - sigma_v_next;
        const float sigma_a = h3_flow_shift(raw_t, 3.0f);
        const float sigma_a_next = h3_flow_shift(next_raw_t, 3.0f);
        const float dt_a = sigma_a - sigma_a_next;
        const float t_v = 1.0f - sigma_v;
        const float t_a = 1.0f - sigma_a;

        // 1. Input projection: [TEXT, COND_VIDEO, AUDIO, VIDEO] -> hidden_fp32 [total_tokens, 5376]
        if (cond_proj_w_ && text_len > 0 && text_embeds.size() >= static_cast<std::size_t>(text_len) * kH3TextDim) {
            run_dense_proj(text_embeds.data(), text_len, kH3TextDim, cond_proj_w_, cond_proj_b_, hidden_fp32.data());
            // 1b. Exact 2-layer TokenRefiner on text stream (BF16 weights in safetensors)
            for (int rb = 0; rb < 2; ++rb) {
                std::string rp = "token_refiner.blocks." + std::to_string(rb);
                const TensorView* rn1 = find_tensor(rp + ".norm1.weight");
                const TensorView* rn2 = find_tensor(rp + ".norm2.weight");
                const TensorView* rqn = find_tensor(rp + ".attn.q_norm.weight");
                const TensorView* rkn = find_tensor(rp + ".attn.k_norm.weight");
                const TensorView* rqkv = find_tensor(rp + ".attn.qkv_proj.weight");
                const TensorView* rout = find_tensor(rp + ".attn.out_proj.weight");
                const TensorView* rfc1 = find_tensor(rp + ".mlp.fc1.weight");
                const TensorView* rfc2 = find_tensor(rp + ".mlp.fc2.weight");
                if (!rqkv || !rout || !rfc1 || !rfc2) break;

                std::vector<float> rw1, rw2;
                decode_vec_f32(rn1, rw1, kH3Hidden, 1.0f);
                decode_vec_f32(rn2, rw2, kH3Hidden, 1.0f);
                std::vector<float> tn(static_cast<std::size_t>(text_len) * kH3Hidden);
                for (int t = 0; t < text_len; ++t) {
                    const float* sr = hidden_fp32.data() + static_cast<std::size_t>(t) * kH3Hidden;
                    float* dr = tn.data() + static_cast<std::size_t>(t) * kH3Hidden;
                    float ss = 0.0f;
                    for (int d = 0; d < kH3Hidden; ++d) ss += sr[d] * sr[d];
                    float inv = 1.0f / std::sqrt(ss / kH3Hidden + 1e-6f);
                    for (int d = 0; d < kH3Hidden; ++d) dr[d] = sr[d] * inv * rw1[d];
                }
                std::vector<float> rqkv_o(static_cast<std::size_t>(text_len) * 3 * kH3InnerDim);
                run_dense_proj(tn.data(), text_len, kH3Hidden, rqkv, nullptr, rqkv_o.data());
                std::vector<float> rQ(static_cast<std::size_t>(kH3Heads) * text_len * kH3HeadDim);
                std::vector<float> rK(rQ.size()), rV(rQ.size()), rA(rQ.size());
                for (int t = 0; t < text_len; ++t) {
                    const float* row = rqkv_o.data() + static_cast<std::size_t>(t) * 3 * kH3InnerDim;
                    for (int h = 0; h < kH3Heads; ++h) {
                        std::size_t dst = (static_cast<std::size_t>(h) * text_len + t) * kH3HeadDim;
                        std::memcpy(rQ.data() + dst, row + h * kH3HeadDim, kH3HeadDim * sizeof(float));
                        std::memcpy(rK.data() + dst, row + kH3InnerDim + h * kH3HeadDim, kH3HeadDim * sizeof(float));
                        std::memcpy(rV.data() + dst, row + 2 * kH3InnerDim + h * kH3HeadDim, kH3HeadDim * sizeof(float));
                    }
                }
                std::vector<float> qnw, knw;
                decode_vec_f32(rqn, qnw, kH3HeadDim, 1.0f);
                decode_vec_f32(rkn, knw, kH3HeadDim, 1.0f);
                for (int h = 0; h < kH3Heads; ++h) {
                    for (int t = 0; t < text_len; ++t) {
                        auto norm_hd = [&](float* p, const std::vector<float>& w) {
                            float ss = 0.0f;
                            for (int d = 0; d < kH3HeadDim; ++d) ss += p[d] * p[d];
                            float inv = 1.0f / std::sqrt(ss / kH3HeadDim + 1e-6f);
                            for (int d = 0; d < kH3HeadDim; ++d) p[d] *= inv * w[d];
                        };
                        norm_hd(rQ.data() + (static_cast<std::size_t>(h) * text_len + t) * kH3HeadDim, qnw);
                        norm_hd(rK.data() + (static_cast<std::size_t>(h) * text_len + t) * kH3HeadDim, knw);
                    }
                }
                AttentionConfig rcfg; rcfg.mode = AttnMode::Flash2;
                attention_neon(rQ.data(), rK.data(), rV.data(), rA.data(), kH3Heads, text_len, kH3HeadDim, rcfg);
                std::vector<float> ra_flat(static_cast<std::size_t>(text_len) * kH3InnerDim);
                for (int t = 0; t < text_len; ++t)
                    for (int h = 0; h < kH3Heads; ++h)
                        std::memcpy(ra_flat.data() + static_cast<std::size_t>(t) * kH3InnerDim + h * kH3HeadDim,
                                    rA.data() + (static_cast<std::size_t>(h) * text_len + t) * kH3HeadDim,
                                    kH3HeadDim * sizeof(float));
                std::vector<float> ro(static_cast<std::size_t>(text_len) * kH3Hidden);
                run_dense_proj(ra_flat.data(), text_len, kH3InnerDim, rout, nullptr, ro.data());
                for (std::size_t i = 0; i < ro.size(); ++i) hidden_fp32[i] += ro[i];

                for (int t = 0; t < text_len; ++t) {
                    const float* sr = hidden_fp32.data() + static_cast<std::size_t>(t) * kH3Hidden;
                    float* dr = tn.data() + static_cast<std::size_t>(t) * kH3Hidden;
                    float ss = 0.0f;
                    for (int d = 0; d < kH3Hidden; ++d) ss += sr[d] * sr[d];
                    float inv = 1.0f / std::sqrt(ss / kH3Hidden + 1e-6f);
                    for (int d = 0; d < kH3Hidden; ++d) dr[d] = sr[d] * inv * rw2[d];
                }
                std::vector<float> r1(static_cast<std::size_t>(text_len) * (2 * kH3FfnDim));
                run_dense_proj(tn.data(), text_len, kH3Hidden, rfc1, nullptr, r1.data());
                std::vector<float> rmid(static_cast<std::size_t>(text_len) * kH3FfnDim);
                for (int t = 0; t < text_len; ++t) {
                    const float* sr = r1.data() + static_cast<std::size_t>(t) * (2 * kH3FfnDim);
                    float* dr = rmid.data() + static_cast<std::size_t>(t) * kH3FfnDim;
                    for (int d = 0; d < kH3FfnDim; ++d) {
                        float g = sr[d];
                        dr[d] = safe_silu(g) * sr[d + kH3FfnDim];
                    }
                }
                run_dense_proj(rmid.data(), text_len, kH3FfnDim, rfc2, nullptr, ro.data());
                for (std::size_t i = 0; i < ro.size(); ++i) hidden_fp32[i] += ro[i];
            }
            if (const TensorView* fn = find_tensor("token_refiner.final_norm.weight")) {
                std::vector<float> fnw;
                decode_vec_f32(fn, fnw, kH3Hidden, 1.0f);
                for (int t = 0; t < text_len; ++t) {
                    float* sr = hidden_fp32.data() + static_cast<std::size_t>(t) * kH3Hidden;
                    float ss = 0.0f;
                    for (int d = 0; d < kH3Hidden; ++d) ss += sr[d] * sr[d];
                    float inv = 1.0f / std::sqrt(ss / kH3Hidden + 1e-6f);
                    for (int d = 0; d < kH3Hidden; ++d) sr[d] = sr[d] * inv * fnw[d];
                }
            }
        }
        if (video_patch_w_ && cond_tokens > 0 && active_cond_latents.size() >= static_cast<std::size_t>(cond_tokens) * kH3VideoPatchDim) {
            run_dense_proj(active_cond_latents.data(), cond_tokens, kH3VideoPatchDim, video_patch_w_, video_patch_b_,
                           hidden_fp32.data() + static_cast<std::size_t>(text_len) * kH3Hidden);
        }
        if (audio_patch_w_ && audio_tokens > 0) {
            run_dense_proj(audio_latent.data(), audio_tokens, kH3AudioDim, audio_patch_w_, audio_patch_b_,
                           hidden_fp32.data() + audio_row_start * kH3Hidden);
        }
        if (video_patch_w_ && video_tokens > 0) {
            run_dense_proj(video_latent.data(), video_tokens, kH3VideoPatchDim, video_patch_w_, video_patch_b_,
                           hidden_fp32.data() + video_row_start * kH3Hidden);
        }

        // Step-level cache skip (LiteCa / TeaCache / TaylorSeer; never skips 2-step or final step)
        if (step_cache.should_skip_step(step, steps, hidden_fp32.data(),
                                        std::min<std::size_t>(hidden_fp32.size(), 65536))) {
            step_cache.forecast_denoised(hidden_fp32.data(), hidden_fp32.size(), sigma_v);
            if (progress_cb) {
                const char* cname = (step_cache.mode == StepCacheMode::LiteCa) ? "LiteCa TTC" : "TeaCache/TaylorSeer";
                progress_cb({step + 1, steps, num_layers_, num_layers_, 0.0, "step_cache",
                             "Step " + std::to_string(step + 1) + "/" + std::to_string(steps) +
                                 " forecasted via " + cname + " (50 layers skipped!)"});
            }
        } else {
            // Snapshot hidden_in for LiteCa residual computation (R = hidden_out - hidden_in)
            std::vector<float> liteca_hidden_in;
            if (step_cache.mode == StepCacheMode::LiteCa) {
                liteca_hidden_in = hidden_fp32;
            }
            // 2. Async Double-Buffered RingFeeder across all 50 W4A8 DiT blocks
            RingFeeder ring(
                num_layers_, cfg.ring_slots,
                [&](int layer, int) {
                    if (tgpu_) {
                        tgpu_->prefetch_layer(layer);
                    } else {
                        const auto& b = blocks_[layer];
                        if (b.file_end > b.file_begin) st_->prefetch_range(b.file_begin, b.file_end - b.file_begin);
                    }
                },
                [&](int layer, int) {
                    if (tgpu_) {
                        tgpu_->evict_layer(layer);
                    } else {
                        const auto& b = blocks_[layer];
                        if (b.file_end > b.file_begin) st_->evict_range(b.file_begin, b.file_end - b.file_begin);
                    }
                });
            ring.start();

            constexpr int kQkvChunk = 2048;
            const int qkv_c = std::min(kQkvChunk, total_tokens);
            std::vector<float> qkv_chunk(static_cast<std::size_t>(qkv_c) * (3 * kH3InnerDim));
            std::vector<float> Q(static_cast<std::size_t>(kH3Heads) * total_tokens * kH3HeadDim);
            std::vector<float> K(static_cast<std::size_t>(kH3Heads) * total_tokens * kH3HeadDim);
            std::vector<float> V(static_cast<std::size_t>(kH3Heads) * total_tokens * kH3HeadDim);
            std::vector<float> attn_out(static_cast<std::size_t>(kH3Heads) * total_tokens * kH3HeadDim);
            std::vector<float> attn_chunk(static_cast<std::size_t>(qkv_c) * kH3InnerDim);
            std::vector<float> o_chunk(static_cast<std::size_t>(qkv_c) * kH3Hidden);
            std::vector<float> ffn_mid(static_cast<std::size_t>(std::min(cfg.ffn_chunk, total_tokens)) * kH3FfnDim);
            std::vector<float> ffn_out(static_cast<std::size_t>(std::min(cfg.ffn_chunk, total_tokens)) * kH3Hidden);

            std::vector<float> norm1_w, norm2_w, mod_v, mod_a, mod_c;
            std::vector<float> adaln_4x6xD(static_cast<std::size_t>(4) * 6 * kH3Hidden, 0.0f);
            const std::size_t mod_slot = static_cast<std::size_t>(6) * kH3Hidden;

            for (int layer = 0; layer < num_layers_; ++layer) {
                auto tl0 = std::chrono::steady_clock::now();
                (void)ring.acquire(layer);
                const auto& blk = blocks_[layer];

                decode_vec_f32(blk.norm1, norm1_w, kH3Hidden, 1.0f);
                decode_vec_f32(blk.norm2, norm2_w, kH3Hidden, 1.0f);

                // Exact AdaLN modulation per modality: 0=VIDEO@t_v, 1=TEXT@t_v, 2=AUDIO@t_a, 3=COND@max(t_v,0.999)
                compute_adaln_mod(blk, t_v, mod_v);
                compute_adaln_mod(blk, t_a, mod_a);
                std::memcpy(adaln_4x6xD.data() + 0 * mod_slot, mod_v.data() + 0 * mod_slot, mod_slot * sizeof(float));
                std::memcpy(adaln_4x6xD.data() + 1 * mod_slot, mod_v.data() + 1 * mod_slot, mod_slot * sizeof(float));
                std::memcpy(adaln_4x6xD.data() + 2 * mod_slot, mod_a.data() + 2 * mod_slot, mod_slot * sizeof(float));
                if (cond_tokens > 0) {
                    compute_adaln_mod(blk, std::max(t_v, 0.999f), mod_c);
                    std::memcpy(adaln_4x6xD.data() + 3 * mod_slot, mod_c.data() + 0 * mod_slot, mod_slot * sizeof(float));
                }

                // 2a. AdaLN Norm1 + Chunked QKV Projection (Hybrid Vulkan 1.3 W4A8 + ARM64 SDOT or OpenCL W4A16!)
                const bool trace_tri = (std::getenv("PIH3_TRACE_TRI") != nullptr);
                auto t_prof0 = std::chrono::steady_clock::now();
                const bool use_vk_hyb = (tgpu_ && cfg.backend == ComputeBackend::HybridHetero && tgpu_vulkan_available());
                apply_modality_adaln_norm(hidden_fp32.data(), norm_buf.data(), total_tokens, kH3Hidden, norm1_w, row_mod, adaln_4x6xD, 0);
                {
                    std::unique_ptr<TgpuVkLinearHandle> qkv_vk;
                    std::unique_ptr<TgpuLinearGpuHandle> qkv_gpu;
                    if (use_vk_hyb) qkv_vk = std::make_unique<TgpuVkLinearHandle>(tgpu_->layer_blob(layer), tgpu_->header().qkv);
                    else if (tgpu_) qkv_gpu = std::make_unique<TgpuLinearGpuHandle>(tgpu_->layer_blob(layer), tgpu_->header().qkv);
                    for (int off = 0; off < total_tokens; off += qkv_c) {
                        const int len = std::min(qkv_c, total_tokens - off);
                        const float* nb_ptr = norm_buf.data() + static_cast<std::size_t>(off) * kH3Hidden;
                        if (use_vk_hyb) {
                            tgpu_w4a8_gemm_vulkan_hybrid(nb_ptr, len, tgpu_->layer_blob(layer), tgpu_->header().qkv, qkv_chunk.data(), qkv_vk.get());
                            if (blk.qkv_lora_a && blk.qkv_lora_b)
                                add_lora_branch(nb_ptr, len, kH3Hidden, blk.qkv_lora_a, blk.qkv_lora_b, qkv_chunk.data());
                        } else if (tgpu_) {
                            tgpu_w4a16_gemm_opencl(nb_ptr, len, tgpu_->layer_blob(layer), tgpu_->header().qkv, qkv_chunk.data(), qkv_gpu.get());
                            if (blk.qkv_lora_a && blk.qkv_lora_b)
                                add_lora_branch(nb_ptr, len, kH3Hidden, blk.qkv_lora_a, blk.qkv_lora_b, qkv_chunk.data());
                        } else {
                            run_linear(cfg, nb_ptr, len, blk.qkv, qkv_chunk.data(), blk.qkv_lora_a, blk.qkv_lora_b);
                        }
                        if (blk.q_lora_a && blk.q_lora_b)
                            add_lora_branch(nb_ptr, len, kH3Hidden, blk.q_lora_a, blk.q_lora_b, qkv_chunk.data(), 3 * kH3InnerDim, 0);
                        if (blk.k_lora_a && blk.k_lora_b)
                            add_lora_branch(nb_ptr, len, kH3Hidden, blk.k_lora_a, blk.k_lora_b, qkv_chunk.data(), 3 * kH3InnerDim, kH3InnerDim);
                        if (blk.v_lora_a && blk.v_lora_b)
                            add_lora_branch(nb_ptr, len, kH3Hidden, blk.v_lora_a, blk.v_lora_b, qkv_chunk.data(), 3 * kH3InnerDim, 2 * kH3InnerDim);

                        for (int i = 0; i < len; ++i) {
                            const int t = off + i;
                            const float* row = qkv_chunk.data() + static_cast<std::size_t>(i) * (3 * kH3InnerDim);
                            for (int h = 0; h < kH3Heads; ++h) {
                                const std::size_t dst = (static_cast<std::size_t>(h) * total_tokens + t) * kH3HeadDim;
                                std::memcpy(Q.data() + dst, row + h * kH3HeadDim, kH3HeadDim * sizeof(float));
                                std::memcpy(K.data() + dst, row + kH3InnerDim + h * kH3HeadDim, kH3HeadDim * sizeof(float));
                                std::memcpy(V.data() + dst, row + 2 * kH3InnerDim + h * kH3HeadDim, kH3HeadDim * sizeof(float));
                            }
                        }
                    }
                }

                // 2b. QK RMSNorm + 3D MMRoPE + Heterogeneous 75% GPU / 25% CPU Parallel Attention!
                auto t_prof1 = std::chrono::steady_clock::now();
                apply_qk_norm_and_rope(Q.data(), kH3Heads, total_tokens, kH3HeadDim, blk.q_norm, cos96, sin96);
                apply_qk_norm_and_rope(K.data(), kH3Heads, total_tokens, kH3HeadDim, blk.k_norm, cos96, sin96);

                const bool spark_active = !attn_cfg.force_dense &&
                                          (total_tokens >= attn_cfg.spark_min_rows) &&
                                          (attn_cfg.mode == AttnMode::SparkSparse || attn_cfg.mode == AttnMode::SparkSage);
                if (tgpu_ && cfg.backend == ComputeBackend::HybridHetero && total_tokens >= 2048 && !spark_active) {
                    // Split 56 heads: 42 heads (75%) on Adreno 740 FP16 OpenCL + 14 heads (25%) concurrently on ARM64 SDOT CPU!
                    constexpr int kGpuHeads = 42;
                    constexpr int kCpuHeads = kH3Heads - kGpuHeads;
                    const std::size_t cpu_off = static_cast<std::size_t>(kGpuHeads) * total_tokens * kH3HeadDim;
                    std::thread cpu_attn_thr([&] {
                        attention_neon(Q.data() + cpu_off, K.data() + cpu_off, V.data() + cpu_off,
                                       attn_out.data() + cpu_off, kCpuHeads, total_tokens, kH3HeadDim, attn_cfg);
                    });
                    const bool gpu_ok = attention_opencl(Q.data(), K.data(), V.data(), attn_out.data(),
                                                         kGpuHeads, total_tokens, kH3HeadDim, attn_cfg);
                    cpu_attn_thr.join();
                    if (!gpu_ok) {
                        attention_neon(Q.data(), K.data(), V.data(), attn_out.data(),
                                       kGpuHeads, total_tokens, kH3HeadDim, attn_cfg);
                    }
                } else if ((cfg.backend == ComputeBackend::OpenCL || (tgpu_ && cfg.backend != ComputeBackend::NeonI8mm)) &&
                    attention_opencl(Q.data(), K.data(), V.data(), attn_out.data(), kH3Heads, total_tokens, kH3HeadDim, attn_cfg)) {
                } else {
                    attention_neon(Q.data(), K.data(), V.data(), attn_out.data(), kH3Heads, total_tokens, kH3HeadDim, attn_cfg);
                }

                // 2c. Chunked OutProj + Gated MSA Residual (upload OutProj weights ONCE per layer!)
                auto t_prof2 = std::chrono::steady_clock::now();
                {
                    std::unique_ptr<TgpuVkLinearHandle> out_vk;
                    std::unique_ptr<TgpuLinearGpuHandle> out_gpu;
                    if (use_vk_hyb && !blk.out_proj_overlay)
                        out_vk = std::make_unique<TgpuVkLinearHandle>(tgpu_->layer_blob(layer), tgpu_->header().out_proj);
                    else if (tgpu_ && !blk.out_proj_overlay)
                        out_gpu = std::make_unique<TgpuLinearGpuHandle>(tgpu_->layer_blob(layer), tgpu_->header().out_proj);
                    for (int off = 0; off < total_tokens; off += qkv_c) {
                        const int len = std::min(qkv_c, total_tokens - off);
                        for (int i = 0; i < len; ++i) {
                            const int t = off + i;
                            float* dst = attn_chunk.data() + static_cast<std::size_t>(i) * kH3InnerDim;
                            for (int h = 0; h < kH3Heads; ++h) {
                                const float* src = attn_out.data() + (static_cast<std::size_t>(h) * total_tokens + t) * kH3HeadDim;
                                std::memcpy(dst + h * kH3HeadDim, src, kH3HeadDim * sizeof(float));
                            }
                        }
                        if (blk.out_proj_overlay) {
                            run_dense_proj(attn_chunk.data(), len, kH3InnerDim, blk.out_proj_overlay, nullptr, o_chunk.data());
                            if (blk.out_lora_a && blk.out_lora_b)
                                add_lora_branch(attn_chunk.data(), len, kH3InnerDim, blk.out_lora_a, blk.out_lora_b, o_chunk.data());
                        } else if (use_vk_hyb) {
                            tgpu_w4a8_gemm_vulkan_hybrid(attn_chunk.data(), len, tgpu_->layer_blob(layer), tgpu_->header().out_proj, o_chunk.data(), out_vk.get());
                            if (blk.out_lora_a && blk.out_lora_b)
                                add_lora_branch(attn_chunk.data(), len, kH3InnerDim, blk.out_lora_a, blk.out_lora_b, o_chunk.data());
                        } else if (tgpu_) {
                            tgpu_w4a16_gemm_opencl(attn_chunk.data(), len, tgpu_->layer_blob(layer), tgpu_->header().out_proj, o_chunk.data(), out_gpu.get());
                            if (blk.out_lora_a && blk.out_lora_b)
                                add_lora_branch(attn_chunk.data(), len, kH3InnerDim, blk.out_lora_a, blk.out_lora_b, o_chunk.data());
                        } else {
                            run_linear(cfg, attn_chunk.data(), len, blk.out_proj, o_chunk.data(), blk.out_lora_a, blk.out_lora_b);
                        }
                        float* h_dst = hidden_fp32.data() + static_cast<std::size_t>(off) * kH3Hidden;
                        for (int i = 0; i < len; ++i) {
                            const int mid = row_mod[off + i];
                            const float* gate = adaln_4x6xD.data() + (static_cast<std::size_t>(mid) * 6 + 2) * kH3Hidden;
                            for (int d = 0; d < kH3Hidden; ++d) {
                                h_dst[static_cast<std::size_t>(i) * kH3Hidden + d] +=
                                    o_chunk[static_cast<std::size_t>(i) * kH3Hidden + d] * gate[d];
                            }
                        }
                    }
                }

                // 2d. AdaLN Norm2 + Chunked Fused Dual-SwiGLU + FC2 (upload FC1 & FC2 weights ONCE per layer!)
                auto t_prof_out_end = std::chrono::steady_clock::now();
                apply_modality_adaln_norm(hidden_fp32.data(), norm_buf.data(), total_tokens, kH3Hidden, norm2_w, row_mod, adaln_4x6xD, 3);
                {
                    std::unique_ptr<TgpuVkLinearHandle> fc1_vk, fc2_vk;
                    std::unique_ptr<TgpuLinearGpuHandle> fc1_gpu, fc2_gpu;
                    if (use_vk_hyb && !blk.fc1_overlay)
                        fc1_vk = std::make_unique<TgpuVkLinearHandle>(tgpu_->layer_blob(layer), tgpu_->header().fc1);
                    else if (tgpu_ && !blk.fc1_overlay)
                        fc1_gpu = std::make_unique<TgpuLinearGpuHandle>(tgpu_->layer_blob(layer), tgpu_->header().fc1, blk.fc1_lora_b);
                    if (use_vk_hyb && !blk.fc2_overlay)
                        fc2_vk = std::make_unique<TgpuVkLinearHandle>(tgpu_->layer_blob(layer), tgpu_->header().fc2);
                    else if (tgpu_ && !blk.fc2_overlay)
                        fc2_gpu = std::make_unique<TgpuLinearGpuHandle>(tgpu_->layer_blob(layer), tgpu_->header().fc2);
                    auto t_prof_ffn_alloc = std::chrono::steady_clock::now();
                    for (int off = 0; off < total_tokens; off += cfg.ffn_chunk) {
                        const int len = std::min(cfg.ffn_chunk, total_tokens - off);
                        if (blk.fc1_overlay) {
                            run_dense_swiglu_swapped(norm_buf.data() + static_cast<std::size_t>(off) * kH3Hidden, len, kH3Hidden,
                                                     blk.fc1_overlay, ffn_mid.data());
                        } else if (use_vk_hyb) {
                            tgpu_w4a8_swiglu_vulkan_hybrid(norm_buf.data() + static_cast<std::size_t>(off) * kH3Hidden, len,
                                                           tgpu_->layer_blob(layer), tgpu_->header().fc1, ffn_mid.data(),
                                                           blk.fc1_lora_a, blk.fc1_lora_b, fc1_vk.get());
                        } else if (tgpu_) {
                            tgpu_w4a16_swiglu_opencl(norm_buf.data() + static_cast<std::size_t>(off) * kH3Hidden, len,
                                                     tgpu_->layer_blob(layer), tgpu_->header().fc1, ffn_mid.data(),
                                                     blk.fc1_lora_a, blk.fc1_lora_b, fc1_gpu.get());
                        } else {
                            run_swiglu(cfg, norm_buf.data() + static_cast<std::size_t>(off) * kH3Hidden, len, blk.fc1, ffn_mid.data(),
                                       blk.fc1_lora_a, blk.fc1_lora_b);
                        }
                        if (blk.fc2_overlay) {
                            run_dense_proj(ffn_mid.data(), len, kH3FfnDim, blk.fc2_overlay, nullptr, ffn_out.data());
                        } else if (use_vk_hyb) {
                            tgpu_w4a8_gemm_vulkan_hybrid(ffn_mid.data(), len, tgpu_->layer_blob(layer), tgpu_->header().fc2, ffn_out.data(), fc2_vk.get());
                            if (blk.fc2_lora_a && blk.fc2_lora_b)
                                add_lora_branch(ffn_mid.data(), len, kH3FfnDim, blk.fc2_lora_a, blk.fc2_lora_b, ffn_out.data());
                        } else if (tgpu_) {
                            tgpu_w4a16_gemm_opencl(ffn_mid.data(), len, tgpu_->layer_blob(layer), tgpu_->header().fc2, ffn_out.data(), fc2_gpu.get());
                            if (blk.fc2_lora_a && blk.fc2_lora_b)
                                add_lora_branch(ffn_mid.data(), len, kH3FfnDim, blk.fc2_lora_a, blk.fc2_lora_b, ffn_out.data());
                        } else {
                            run_linear(cfg, ffn_mid.data(), len, blk.fc2, ffn_out.data(), blk.fc2_lora_a, blk.fc2_lora_b);
                        }
                        float* h_dst = hidden_fp32.data() + static_cast<std::size_t>(off) * kH3Hidden;
                        for (int i = 0; i < len; ++i) {
                            const int mid = row_mod[off + i];
                            const float* gate = adaln_4x6xD.data() + (static_cast<std::size_t>(mid) * 6 + 5) * kH3Hidden;
                            for (int d = 0; d < kH3Hidden; ++d) {
                                h_dst[static_cast<std::size_t>(i) * kH3Hidden + d] +=
                                    ffn_out[static_cast<std::size_t>(i) * kH3Hidden + d] * gate[d];
                            }
                        }
                    }
                    if (trace_tri) {
                        auto t_prof_ffn_end = std::chrono::steady_clock::now();
                        auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                        std::printf("  [layer %d] qkv=%.0fms attn=%.0fms out=%.0fms ffn_alloc=%.0fms ffn_run=%.0fms\n",
                                    layer, ms(t_prof0, t_prof1), ms(t_prof1, t_prof2), ms(t_prof2, t_prof_out_end),
                                    ms(t_prof_out_end, t_prof_ffn_alloc), ms(t_prof_ffn_alloc, t_prof_ffn_end));
                    }
                }
                ring.release(layer);
                auto tl1 = std::chrono::steady_clock::now();
                double l_ms = std::chrono::duration<double, std::milli>(tl1 - tl0).count();
                if (progress_cb) {
                    progress_cb({step + 1, steps, layer + 1, num_layers_, l_ms, "dit_denoise",
                                 "Step " + std::to_string(step + 1) + "/" + std::to_string(steps) +
                                     " • Layer " + std::to_string(layer + 1) + "/" + std::to_string(num_layers_)});
                }
            }

            step_cache.record_step(liteca_hidden_in.empty() ? nullptr : liteca_hidden_in.data(),
                                   hidden_fp32.data(), hidden_fp32.size(),
                                   hidden_fp32.data(), std::min<std::size_t>(hidden_fp32.size(), 65536),
                                   sigma_v);
        }

        // 3. FinalLayer AdaLN Norm + OutProj + Official Euler Flow Update
        if (step == steps - 1) {
            final_video_features.assign(hidden_fp32.begin() + video_row_start * kH3Hidden,
                                        hidden_fp32.begin() + (video_row_start + video_tokens) * kH3Hidden);
        }
        auto apply_final_norm = [&](const float* src, int rows, float t_mod, std::vector<float>& dst) {
            dst.resize(static_cast<std::size_t>(rows) * kH3Hidden);
            std::vector<float> fnw;
            decode_vec_f32(final_norm_w_, fnw, kH3Hidden, 1.0f);
            std::vector<float> shift(kH3Hidden, 0.0f), scale(kH3Hidden, 0.0f);
            if (adaln_t_table_ && final_adaln_w_) {
                const float pos = std::max(0.0f, std::min(1024.0f, t_mod * 1024.0f));
                const int i0 = static_cast<int>(std::floor(pos)), i1 = std::min(1024, i0 + 1);
                const float frac = pos - static_cast<float>(i0);
                const float* tbl = reinterpret_cast<const float*>(adaln_t_table_->data);
                float tv[8];
                for (int j = 0; j < 8; ++j) tv[j] = tbl[i0 * 8 + j] * (1.0f - frac) + tbl[i1 * 8 + j] * frac;
                for (int d = 0; d < kH3Hidden; ++d) {
                    float s0 = final_adaln_b_ ? read_elem_f32(final_adaln_b_, static_cast<std::size_t>(d)) : 0.0f;
                    float s1 = final_adaln_b_ ? read_elem_f32(final_adaln_b_, static_cast<std::size_t>(kH3Hidden + d)) : 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        s0 += read_elem_f32(final_adaln_w_, static_cast<std::size_t>(d) * 8 + j) * tv[j];
                        s1 += read_elem_f32(final_adaln_w_, static_cast<std::size_t>(kH3Hidden + d) * 8 + j) * tv[j];
                    }
                    shift[d] = s0;
                    scale[d] = s1;
                }
            }
            for (int r = 0; r < rows; ++r) {
                const float* sr = src + static_cast<std::size_t>(r) * kH3Hidden;
                float* dr = dst.data() + static_cast<std::size_t>(r) * kH3Hidden;
                float ss = 0.0f;
                for (int d = 0; d < kH3Hidden; ++d) ss += sr[d] * sr[d];
                float inv = 1.0f / std::sqrt(ss / kH3Hidden + 1e-6f);
                for (int d = 0; d < kH3Hidden; ++d) dr[d] = (sr[d] * inv * fnw[d]) * (1.0f + scale[d]) + shift[d];
            }
        };
        if (final_vid_w_ && video_tokens > 0) {
            std::vector<float> vid_norm, v_vel(static_cast<std::size_t>(video_tokens) * kH3VideoPatchDim);
            apply_final_norm(hidden_fp32.data() + video_row_start * kH3Hidden, video_tokens, t_v, vid_norm);
            run_dense_proj(vid_norm.data(), video_tokens, kH3Hidden, final_vid_w_, final_vid_b_, v_vel.data());
            if (vid_basis_a_ && vid_basis_b_) {
                add_horizon_basis_branch(vid_norm.data(), video_tokens, kH3Hidden, kH3VideoPatchDim,
                                         vid_basis_a_, vid_basis_b_, sigma_v, sigma_v_next, 12.0f, v_vel.data());
            }
            if (next_grows) {
                const auto& next_stg = spectral_stages[static_cast<std::size_t>(step + 1)];
                // Recover clean x0_coarse = x_t + sigma_v * v_vel, 2D-DCT grow to next stage, re-noise at sigma_v_next!
                std::vector<float> x0_coarse(video_latent.size());
                for (std::size_t i = 0; i < video_latent.size(); ++i) {
                    x0_coarse[i] = video_latent[i] + sigma_v * v_vel[i];
                }
                std::vector<float> x0_next;
                grow_video_latent_dct(x0_coarse.data(), t_lat, cur_h_tok, cur_w_tok,
                                      next_stg.h_tok, next_stg.w_tok,
                                      /*preserve_signal_amplitude=*/true, x0_next);
                std::vector<float> eps_next;
                const float* eps_ptr = nullptr;
                if (next_stg.h_tok == full_h_tok && next_stg.w_tok == full_w_tok) {
                    eps_ptr = eps_full.data();
                } else {
                    shrink_video_latent_dct(eps_full.data(), t_lat, full_h_tok, full_w_tok,
                                            next_stg.h_tok, next_stg.w_tok,
                                            /*preserve_signal_amplitude=*/false, eps_next);
                    eps_ptr = eps_next.data();
                }
                video_latent.resize(x0_next.size());
                const float one_minus_s = 1.0f - sigma_v_next;
                for (std::size_t i = 0; i < video_latent.size(); ++i) {
                    video_latent[i] = one_minus_s * x0_next[i] + sigma_v_next * eps_ptr[i];
                }
                std::printf("[Spectral] Step %d -> %d: DCT-II grew video latent %dx%d -> %dx%d tok (sigma_next=%.4f)\n",
                            step + 1, step + 2, cur_w_tok, cur_h_tok, next_stg.w_tok, next_stg.h_tok, sigma_v_next);
            } else {
                for (std::size_t i = 0; i < video_latent.size(); ++i) {
                    video_latent[i] += dt_v * v_vel[i];
                }
            }
        }
        if (final_aud_w_ && audio_tokens > 0) {
            std::vector<float> aud_norm, a_vel(static_cast<std::size_t>(audio_tokens) * kH3AudioDim);
            apply_final_norm(hidden_fp32.data() + audio_row_start * kH3Hidden, audio_tokens, t_a, aud_norm);
            run_dense_proj(aud_norm.data(), audio_tokens, kH3Hidden, final_aud_w_, final_aud_b_, a_vel.data());
            if (aud_basis_a_ && aud_basis_b_) {
                add_horizon_basis_branch(aud_norm.data(), audio_tokens, kH3Hidden, kH3AudioDim,
                                         aud_basis_a_, aud_basis_b_, sigma_a, sigma_a_next, 3.0f, a_vel.data());
            }
            for (std::size_t i = 0; i < static_cast<std::size_t>(audio_tokens) * kH3AudioDim; ++i) {
                audio_latent[i] += dt_a * a_vel[i];
            }
        }
    }

    final_video_latent = std::move(video_latent);
    final_audio_latent = std::move(audio_latent);
    return true;
}

} // namespace pih3
