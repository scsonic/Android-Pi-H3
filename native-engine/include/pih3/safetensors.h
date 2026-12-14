#pragma once

#include "pih3/mmap_file.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace pih3 {

enum class Dtype : std::uint8_t {
    F32,
    F16,
    BF16,
    I8,
    U8,
    I32,
    I64,
    F64,
    F8_E4M3,
    Unknown
};

struct TensorView {
    Dtype dtype = Dtype::Unknown;
    std::vector<std::int64_t> shape;
    std::size_t file_offset = 0;
    std::size_t bytes = 0;
    const std::uint8_t* data = nullptr;

    std::size_t numel() const noexcept {
        std::size_t n = 1;
        for (auto d : shape) n *= static_cast<std::size_t>(d);
        return n;
    }
};

// Tela-compatible W4A8/INT4 linear layer descriptor inside a .safetensors checkpoint:
//   <prefix>.q_weight     : U8   [N, K/2]      (2's complement signed 4-bit, Walsh-Hadamard rotated)
//   <prefix>.w_scale      : F16  [N, K/group]  (group in {64, 128, 256})
//   <prefix>.lora_up      : BF16 [N, rank]     (SVDQuant low-rank residual, rank in 8..64)
//   <prefix>.lora_down    : BF16 [rank, K]
//   <prefix>.smooth_scale : BF16 [K]           (SmoothQuant channel-wise divisor)
//   <prefix>.bias         : BF16/F32 [N]       (optional)
struct TelaW4A8LayerView {
    const TensorView* q_weight = nullptr;
    const TensorView* w_scale = nullptr;
    const TensorView* lora_up = nullptr;
    const TensorView* lora_down = nullptr;
    const TensorView* smooth_scale = nullptr;
    const TensorView* bias = nullptr;
    int N = 0;
    int K = 0;
    int group_size = 128;
    int rank = 0;

    bool valid() const noexcept { return q_weight && w_scale && N > 0 && K > 0; }
};

class SafetensorsFile {
public:
    explicit SafetensorsFile(const std::string& path);

    bool has(std::string_view name) const;
    const TensorView& at(std::string_view name) const;
    const std::vector<std::string>& names() const noexcept { return names_; }
    const std::unordered_map<std::string, std::string>& metadata() const noexcept { return metadata_; }
    const MappedFile& file() const noexcept { return file_; }

    // Inspect a Tela INT4/W4A8 layer by key prefix (tries both with and without "model.diffusion_model.")
    TelaW4A8LayerView inspect_w4a8_layer(std::string_view prefix) const;

    // Advise OS page cache for a full transformer block's tensors
    void prefetch_range(std::size_t offset, std::size_t bytes) const noexcept {
        file_.advise_willneed(offset, bytes);
    }
    void evict_range(std::size_t offset, std::size_t bytes) const noexcept {
        file_.advise_dontneed(offset, bytes);
    }

private:
    MappedFile file_;
    std::vector<std::string> names_;
    std::unordered_map<std::string, TensorView> tensors_;
    std::unordered_map<std::string, std::string> metadata_;
};

} // namespace pih3
