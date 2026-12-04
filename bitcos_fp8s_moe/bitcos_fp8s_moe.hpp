// Host side of the BITCOS x E4M3-scale MoE experts shared by the decode and prefill drivers.
#pragma once

#include <CL/cl.h>

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "bitcos.hpp"
#include "dt16.hpp"

constexpr int kGS = 128;

inline float e4m3_to_f(uint8_t b) {
    const int e = (b >> 3) & 15, m = b & 7;
    const float v = e ? std::ldexp(1.0f + m / 8.0f, e - 7) : std::ldexp(m / 8.0f, -6);
    return (b & 0x80) ? -v : v;
}

// one projection of all experts: the experts' sign-interleaved BITCOS buffers back to back
struct Proj {
    int E, K, N;
    std::vector<Bitcos> raw;         // pack_bitcos layout (reference decode)
    std::vector<uint32_t> buf, off;  // off[e]: first word of expert e (multiple of 16), off[E] = size
    std::vector<uint32_t> SR;        // [E, LS-1, N]
    std::vector<uint8_t> S;          // E4M3 [E][ceil(K/256), N, 2] (step pairs, common/e4m3.clh)
    size_t s_per_expert() const { return (size_t)((K / kGS + 1) / 2) * N * 2; }
    size_t s_elems() const { return (size_t)E * s_per_expert(); }
    // index of the scale of expert e, 128-K group g, column n
    size_t s_idx(int e, int g, int n) const { return e * s_per_expert() + ((size_t)(g / 2) * N + n) * 2 + g % 2; }
    // bytes a GEMV over expert e reads: BITCOS words (incl. interleave pad) + scales + slice ranks
    double expert_bytes(int e, int ls) const {
        return 4.0 * (off[e + 1] - off[e]) + 1.0 * (K / kGS) * N + 4.0 * (ls - 1) * N;
    }
    // [N][K] codes of expert e
    std::vector<int8_t> decode(int e) const {
        std::vector<int8_t> c((size_t)N * K);
        for (int n = 0; n < N; ++n) bitcos_decode_col(raw[e], n, c.data() + (size_t)n * K);
        return c;
    }
};

inline void fill_proj(Proj &p, double z, int ls, std::mt19937 &rng, uint64_t seed, int il_pad = 2) {
    p.raw.resize(p.E);
    p.off.assign(p.E + 1, 0);
    p.buf.clear();
    p.SR.assign((size_t)p.E * (ls - 1) * p.N, 0);
    for (int e = 0; e < p.E; ++e) {
        p.raw[e] = bitcos_random(p.K, p.N, z, seed * 1000003u + e);
        const Bitcos il = bitcos_interleave_signs(p.raw[e], il_pad);
        p.off[e] = (uint32_t)p.buf.size();
        p.buf.insert(p.buf.end(), il.buf.begin(), il.buf.end());
        p.buf.resize((p.buf.size() + 15) / 16 * 16, 0u);
        const auto sr = bitcos_slice_ranks(p.raw[e], ls);
        std::copy(sr.begin(), sr.end(), p.SR.begin() + (size_t)e * (ls - 1) * p.N);
    }
    p.off[p.E] = (uint32_t)p.buf.size();
    p.S.resize(p.s_elems());
    // E4M3 codes 0x08..0x17 (exponents 1, 2): 0.0156 .. 0.0547, the range of the fp16 drivers' scales
    for (auto &s : p.S) s = (uint8_t)(0x08 + rng() % 16);
}
