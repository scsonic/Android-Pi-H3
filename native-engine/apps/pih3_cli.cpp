#include "pih3/dwd_decoder.h"
#include "pih3/h3_model.h"
#include "pih3/opencl_runtime.h"
#include "pih3/thread_pool.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

using namespace pih3;

static void print_usage() {
    std::printf(
        "PiH3-Native CLI (Tela-Compatible W4A8 Safetensors • ARM64 i8mm NEON + Adreno OpenCL)\n"
        "Usage:\n"
        "  pih3_cli --checkpoint <file.safetensors> [options]\n"
        "Options:\n"
        "  --variant  pih3-2step | pih3-4step | ref2va-4step  (default: pih3-2step)\n"
        "  --backend  neon | opencl | hybrid                  (default: neon)\n"
        "  --attn     flash2 | sage | spark | spark+sage      (default: spark+sage)\n"
        "  --cache    off | tea | taylor | liteca             (default: off for 2step, liteca for 4step)\n"
        "  --spectral off | on | speed                        (Spectral Tracing 2D DCT-II coarse-to-fine, default: off)\n"
        "  --codecopsd on | off                               (default: on)\n"
        "  --size     WxH                                     (default: 384x512)\n"
        "  --frames   N                                       (default: 22)\n"
        "  --steps    2 | 4                                   (default: 2)\n"
        "  --seed     N                                       (default: 42)\n"
        "  --text-bin <precomputed_text_5120.bin>             (optional Qwen3-VL text embeds)\n"
        "  --dwd      <pi_h3_1_5_*_dwd_adapter.safetensors>   (optional SolH3DWDHead RGB decode)\n"
        "  --out-dir  <dir>                                   (output dir for frame_XXXX.ppm)\n");
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    std::string ckpt, adapter_path, text_bin_path, cond_latent_path, dwd_path, out_dir, save_latent_path;
    H3RunConfig cfg;
    cfg.width = 384;
    cfg.height = 512;
    cfg.frames = 22;
    cfg.steps = 2;
    bool cache_explicit = false;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
        if (a == "--checkpoint" || a == "-c") ckpt = next();
        else if (a == "--adapter") adapter_path = next();
        else if (a == "--cond-latent") cond_latent_path = next();
        else if (a == "--variant") {
            std::string v = next();
            if (v == "pih3-4step") { cfg.variant = ModelVariant::PiH3_4Step; cfg.steps = 4; }
            else if (v == "ref2va-4step") { cfg.variant = ModelVariant::Ref2VA_4Step; cfg.steps = 4; }
            else { cfg.variant = ModelVariant::PiH3_2Step; cfg.steps = 2; }
        } else if (a == "--backend") {
            std::string b = next();
            if (b == "opencl") cfg.backend = ComputeBackend::OpenCL;
            else if (b == "hybrid") cfg.backend = ComputeBackend::HybridHetero;
            else cfg.backend = ComputeBackend::NeonI8mm;
        } else if (a == "--attn") {
            std::string m = next();
            if (m == "flash2") cfg.attn.mode = AttnMode::Flash2;
            else if (m == "sage") cfg.attn.mode = AttnMode::SageInt8;
            else if (m == "spark") cfg.attn.mode = AttnMode::SparkSparse;
            else cfg.attn.mode = AttnMode::SparkSage;
        } else if (a == "--cache") {
            cache_explicit = true;
            std::string c = next();
            if (c == "tea") cfg.step_cache = StepCacheMode::TeaCache;
            else if (c == "taylor") cfg.step_cache = StepCacheMode::TaylorSeer;
            else if (c == "liteca") cfg.step_cache = StepCacheMode::LiteCa;
            else cfg.step_cache = StepCacheMode::Off;
        } else if (a == "--spectral") {
            std::string sp = next();
            if (sp == "on") cfg.spectral = SpectralMode::On;
            else if (sp == "speed") cfg.spectral = SpectralMode::Speed;
            else cfg.spectral = SpectralMode::Off;
        } else if (a == "--codecopsd") {
            cfg.enable_codecopsd = (next() != "off");
        } else if (a == "--size") {
            std::string s = next();
            auto pos = s.find('x');
            if (pos != std::string::npos) {
                cfg.width = std::atoi(s.substr(0, pos).c_str());
                cfg.height = std::atoi(s.substr(pos + 1).c_str());
            }
        } else if (a == "--frames") {
            cfg.frames = std::atoi(next().c_str());
        } else if (a == "--steps") {
            cfg.steps = std::atoi(next().c_str());
        } else if (a == "--seed") {
            cfg.seed = std::atoi(next().c_str());
        } else if (a == "--text-bin") {
            text_bin_path = next();
        } else if (a == "--dwd") {
            dwd_path = next();
        } else if (a == "--out-dir" || a == "-o") {
            out_dir = next();
        } else if (a == "--save-latent") {
            save_latent_path = next();
        } else if (a == "--help" || a == "-h") {
            print_usage();
            return 0;
        }
    }

    if (ckpt.empty()) {
        print_usage();
        return 1;
    }
    if (!cache_explicit && cfg.steps >= 4) {
        cfg.step_cache = StepCacheMode::LiteCa;
    }

    std::printf("Loading Tela W4A8 checkpoint: %s%s%s\n", ckpt.c_str(),
                adapter_path.empty() ? "" : " + adapter: ", adapter_path.c_str());
    H3StreamingDiT dit(ckpt, adapter_path);
    if (!dit.is_valid()) {
        std::fprintf(stderr, "ERROR: Failed to load valid Tela W4A8 blocks from %s\n", ckpt.c_str());
        return 2;
    }
    std::printf("Loaded %d streaming %s DiT blocks (detected %s%s) | CPU=%d threads | OpenCL=%s\n",
                dit.num_layers(), dit.is_tgpu() ? ".asft Coalesced SoA W4A8" : "W4A8",
                dit.is_ref2va() ? "Ref2VA" : "FL2VA/pi-H3",
                dit.has_dwd() ? " + embedded SolH3DWDHead" : "",
                ThreadPool::global().num_threads(),
                OpenCLRuntime::global().available() ? OpenCLRuntime::global().device_name().c_str() : "OFF");
    if (dwd_path.empty() && dit.has_dwd()) {
        dwd_path = ckpt;
    }

    int text_len = 64;
    std::vector<float> text_embeds(static_cast<std::size_t>(text_len) * kH3TextDim, 0.01f);
    if (!text_bin_path.empty()) {
        std::ifstream ifs(text_bin_path, std::ios::binary);
        std::int32_t hdr[2] = {0, 0};
        if (ifs.read(reinterpret_cast<char*>(hdr), sizeof(hdr)) && hdr[0] > 0 && hdr[1] == kH3TextDim) {
            text_len = hdr[0];
            text_embeds.resize(static_cast<std::size_t>(text_len) * kH3TextDim);
            ifs.read(reinterpret_cast<char*>(text_embeds.data()),
                     static_cast<std::streamsize>(text_embeds.size() * sizeof(float)));
            std::printf("Loaded precomputed Qwen3-VL text bin: %s (%d tokens x %d)\n",
                        text_bin_path.c_str(), text_len, kH3TextDim);
        }
    }
    std::vector<float> cond_latents;
    std::vector<int> cond_indices;
    if (!cond_latent_path.empty()) {
        std::ifstream cfs(cond_latent_path, std::ios::binary);
        std::int32_t chdr[3] = {0, 0, 0}; // [h_tok, w_tok, 96]
        if (cfs.read(reinterpret_cast<char*>(chdr), sizeof(chdr)) && chdr[0] > 0 && chdr[1] > 0 && chdr[2] == kH3VideoPatchDim) {
            cond_indices = {0};
            cond_latents.resize(static_cast<std::size_t>(chdr[0]) * chdr[1] * kH3VideoPatchDim);
            cfs.read(reinterpret_cast<char*>(cond_latents.data()),
                     static_cast<std::streamsize>(cond_latents.size() * sizeof(float)));
            std::printf("Loaded real I2VA cond latent: %s (%dx%dx%d)\n",
                        cond_latent_path.c_str(), chdr[0], chdr[1], chdr[2]);
        }
    }

    std::vector<float> vid_feat, vid_lat, aud_out;
    bool ok = dit.denoise(cfg, text_embeds, text_len, cond_latents, cond_indices, vid_feat, vid_lat, aud_out,
                          [](const H3Progress& p) {
                              std::printf("[%s] %s (%.1f ms)\n", p.stage.c_str(), p.message.c_str(), p.layer_ms);
                              std::fflush(stdout);
                          });
    std::printf("Denoise finished: ok=%d | video_features=%zu | video_latents=%zu | audio_latents=%zu\n",
                ok ? 1 : 0, vid_feat.size(), vid_lat.size(), aud_out.size());

    if (ok && !save_latent_path.empty() && !vid_lat.empty()) {
        const int aligned = align_h3_frames(cfg.frames);
        const int t_lat = h3_video_latent_t(aligned);
        const int h_tok = (cfg.height / 16) / 2;
        const int w_tok = (cfg.width / 16) / 2;
        std::ofstream ofs(save_latent_path, std::ios::binary);
        std::int32_t hdr[4] = {t_lat, h_tok, w_tok, kH3VideoPatchDim};
        ofs.write(reinterpret_cast<const char*>(hdr), sizeof(hdr));
        ofs.write(reinterpret_cast<const char*>(vid_lat.data()),
                  static_cast<std::streamsize>(vid_lat.size() * sizeof(float)));
        std::printf("Saved denoised video latent -> %s (%dx%dx%dx%d)\n",
                    save_latent_path.c_str(), t_lat, h_tok, w_tok, kH3VideoPatchDim);
    }
    if (ok && !dwd_path.empty() && !out_dir.empty()) {
        std::printf("Decoding RGB frames via pure-C++ SolH3DWDHead (%s) -> %s\n", dwd_path.c_str(), out_dir.c_str());
        SolH3DwdDecoder dwd(dwd_path);
        const int aligned = align_h3_frames(cfg.frames);
        const int t_lat = h3_video_latent_t(aligned);
        const int h_tok = (cfg.height / 16) / 2;
        const int w_tok = (cfg.width / 16) / 2;
        float final_t_emb[8] = {0};
        dit.lookup_final_t_emb(cfg.steps, final_t_emb);
        int n_frames = dwd.decode_to_ppm(vid_feat, t_lat, h_tok, w_tok, final_t_emb, out_dir);
        std::printf("DWD decoded %d RGB PPM frames into %s\n", n_frames, out_dir.c_str());
    }
    return ok ? 0 : 3;
}
