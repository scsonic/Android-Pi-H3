#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace pih3 {

using bf16_t = std::uint16_t;
using fp16_t = std::uint16_t;

inline float bf16_to_f32(bf16_t v) noexcept {
    std::uint32_t u = static_cast<std::uint32_t>(v) << 16;
    float f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

inline bf16_t f32_to_bf16(float f) noexcept {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    // Round-to-nearest-even
    std::uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<bf16_t>(u >> 16);
}

inline float fp16_to_f32(fp16_t h) noexcept {
    std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000u) << 16;
    std::uint32_t exp = (h >> 10) & 0x1Fu;
    std::uint32_t mant = h & 0x03FFu;
    std::uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            // Subnormal
            float f = static_cast<float>(mant) * (1.0f / 16777216.0f);
            return sign ? -f : f;
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, sizeof(f));
    return f;
}

inline fp16_t f32_to_fp16(float f) noexcept {
    std::uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    std::uint32_t sign = (u >> 16) & 0x8000u;
    int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<fp16_t>(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<fp16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<fp16_t>(sign | 0x7BFFu); // clamp finite max 65504
    }
    return static_cast<fp16_t>(sign | (static_cast<std::uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

constexpr std::size_t round_up(std::size_t v, std::size_t align) noexcept {
    return (v + align - 1) & ~(align - 1);
}

// Overflow-safe SiLU under -ffast-math: avoids exp(-g)=+Inf -> NaN when g < -88.7f (e.g., Layer 50 outliers)
inline float safe_silu(float g) noexcept {
    if (g < -60.0f) return 0.0f;
    if (g > 60.0f) return g;
    return g / (1.0f + std::exp(-g));
}

} // namespace pih3
