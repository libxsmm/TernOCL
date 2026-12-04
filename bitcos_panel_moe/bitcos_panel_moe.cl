// BITCOS MoE prefill as L3-resident int2 expert groups + fp16/bf16 DPAS (bitcos_panel_f16's scheme per expert
// group). Routing / gather / combine are int2_moe_prefill.cl's; per projection and group of EG experts:
//
//   bitcos_moe_to_int2   decodes the group's BITCOS experts (sign-interleaved, as bitcos_moe) into the int2
//                        scratch B2 [EG][K/16, N] (XeTLA layout); experts without tokens are skipped
//   bitcos_pmoe_gemm_mt  int2_moe_gemm_mt over the row tiles of experts [e0, e1), B from B2
//
// Build with -DSIGN_IL, MT_M, MT_N, WG_M, WG_N, TOPK, NUM_EXPERTS, 256 GRF.

#include "int2_moe_prefill.cl"

#ifndef SIGN_IL
#error "bitcos_panel_moe.cl: the expert buffers are sign-interleaved, build with -DSIGN_IL"
#endif

#include "bitcos_decode8.clh"

// global {N, e1 - e0}, local {16 * DWG, 1}
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void bitcos_moe_to_int2(const __global int *meta, const __global uint *B_all, const __global uint *O,
        __global uint *B2, int N, int K, int e0) {
    __local uchar lut[256];
    build_lut8(lut);
    const int lane = get_sub_group_local_id();
    const int nl = get_global_id(0) - lane, e = e0 + get_global_id(1);
    if (nl >= N || meta[e + 1] == meta[e]) return;
    const __global uint *B = B_all + O[e];
    const size_t bw = (size_t)(K / 32) * N;
    const __global uint *signs = B + bw + N;
    const uint off = B[bw + nl + lane];
    uint rank = 0u;
    __global uint *D = B2 + (size_t)(e - e0) * (K / 16) * N + nl;
    for (int s = 0; s < K / GS; ++s) {
        uint w[8];
        decode_step8(lut, B, signs, off, &rank, N, K, nl, s * GS, w);
        for (int c = 0; c < 8; ++c) intel_sub_group_block_write(D + (size_t)(s * 8 + c) * N, w[c]);
    }
}

// global {column blocks, upper bound of the group's row tiles}
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_pmoe_gemm_mt(const __global int *meta, const __global dt *A_all, const __global uint *B2,
        const __global dt *S_all, __global ct *C_all, const __global dt *Other_all, int N, int K, int e0, int e1) {
    const int tile = meta[NUM_EXPERTS + 1 + e0] + get_group_id(1);
    if (tile >= meta[NUM_EXPERTS + 1 + e1]) return;
    int lo = e0, hi = e1 - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (meta[NUM_EXPERTS + 1 + mid] <= tile) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int row0 = meta[e];
    const int M = meta[e + 1] - row0;
    const __global uint *B = B2 + (size_t)(e - e0) * (K / 16) * N;
    const __global dt *S = S_all + (size_t)e * (K / GS) * N;
    const __global dt *A = A_all + (size_t)row0 * K;
    __global ct *C = C_all + (size_t)row0 * N;
    const __global dt *Other = Other_all + (size_t)row0 * N;
    const __global ct *Bias = 0;

    // from here on, int2_moe_gemm_mt
    const int sg = get_sub_group_id();
    const int m0 = ((tile - meta[NUM_EXPERTS + 1 + e]) * WG_M + sg / WG_N) * MT_M;
    const int n0 = (get_group_id(0) * WG_N + sg % WG_N) * MT_N;

    float8 acc[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) acc[i][j] = 0.0f;

    for (int s = 0; s < K / GS; ++s) {
        uint w[NB][8];
        uint s2[NB];
        for (int j = 0; j < NB; ++j) {
            intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)B, N * 4, K / 16, N * 4,
                    (int2)(n0 + 16 * j, s * 8), w[j]);
            ushort sc;
            intel_sub_group_2d_block_read_16b_1r16x1c((__global void *)S, N * 2, K / GS, N * 2,
                    (int2)(n0 + 16 * j, s), &sc);
            s2[j] = (uint)sc * 0x10001u;
        }
#pragma unroll
        for (int c2 = 0; c2 < GS / AK; ++c2) {
            ushort a[MT_M / AR][AK / 16 * AR];
            for (int i = 0; i < MT_M / AR; ++i)
                A_READ((__global void *)A, K * 2, M, K * 2, (int2)(s * GS + AK * c2, m0 + AR * i), a[i]);
#pragma unroll
            for (int h = 0; h < AK / 16; ++h)
                for (int j = 0; j < NB; ++j) {
                    const int8 b = dq_word(w[j][AK / 16 * c2 + h], s2[j]);
                    for (int i = 0; i < MB; ++i)
                        acc[i][j] = MAD(as_short8(vload8(0,
                                &a[i / (AR / 8)][h * AR + 8 * (i % (AR / 8))])), b, acc[i][j]);
                }
        }
    }

    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) {
            float8 v = acc[i][j];
            __asm__ volatile("" : "+rw"(v));
            epi_store8x16(C, Other, Bias, M, N, m0 + 8 * i, n0 + 16 * j, v);
        }
}
