// Host side of the 1-bit MoE experts shared by the decode and prefill drivers.
#pragma once

#include <CL/cl.h>

#include <cstdint>
#include <random>
#include <vector>

#include "dt16.hpp"

constexpr int kGS = 128;

// one projection of all experts: B [E, K/32, N] select masks, S [E, K/128, N]. In K32 row kp and 16-column
// block n0, word (kp, n0 + p) bit j = weight (row 32kp + 2p + (j & 1), column n0 + j/2); bit 1 -> -1.
struct Proj {
    int E, K, N;
    std::vector<uint32_t> B;
    std::vector<dt16> S;
    cl_mem dB = nullptr, dS = nullptr;
    size_t b_words() const { return (size_t)E * (K / 32) * N; }
    size_t s_elems() const { return (size_t)E * (K / kGS) * N; }
    double expert_bytes() const { return (double)K / 8 * N + (double)K / kGS * N * 2; }
    float w(int e, int k, int n) const {
        const int r = k % 32, p = r / 2, j = (n % 16) * 2 + (r & 1);
        const uint32_t word = B[((size_t)e * (K / 32) + k / 32) * N + n / 16 * 16 + p];
        return ((word >> j) & 1u ? -1.0f : 1.0f) * tof(S[((size_t)e * (K / kGS) + k / kGS) * N + n]);
    }
};

inline void fill_proj(Proj &p, std::mt19937 &rng) {
    p.B.resize(p.b_words());
    p.S.resize(p.s_elems());
    std::uniform_int_distribution<uint32_t> u32;
    std::uniform_real_distribution<float> us(0.005f, 0.05f);
    for (auto &w : p.B) w = u32(rng);
    for (auto &s : p.S) s = fromf(us(rng));
}
