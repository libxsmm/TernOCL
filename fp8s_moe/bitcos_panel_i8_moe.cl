// MoE prefill on BITCOS experts as L3-resident int2 panels + native s8 x s2 DPAS, E4M3 scales. Per projection
// and group of EG experts:
//
//   bitcos_moe_to_int2   decodes the group's BITCOS experts (sign-interleaved) into the int2 scratch
//                        B2 [EG][K/16, N] (XeTLA int2 words), skipping experts without rows
//   bitcos_pmoe_gemm_i8  int2_moe_gemm_mt_i8 (upfront int8 activations, QMODE 0) over the group's row tiles, B from
//                        B2, scales E4M3 step pairs per expert
// Routing, int8 quantization, gather and combine are int2_moe_prefill_int8.cl's (int2_moe_route, quant_a,
// int2_moe_gather_q, int2_moe_combine). The panel trades one decode pass per projection (BITCOS read once,
// int2 kept in L3) for a GEMM inner loop without a decode, so it pays at large T, where the fused BITCOS GEMM
// would decode every expert's weights once per row tile.
//
// Build with -DSIGN_IL -DFP8S -DQMODE=0 -DWRITE_Q, MT_M, MT_N, WG_M, WG_N, TOPK, NUM_EXPERTS, 256 GRF;
// POSTOP / OUT_F32 per projection as int2_moe_prefill_int8.cl.

#include "int2_moe_prefill_int8.cl"

#ifndef SIGN_IL
#error "bitcos_panel_i8_moe.cl: the expert buffers are sign-interleaved, build with -DSIGN_IL"
#endif
#if QMODE != 0
#error "bitcos_panel_i8_moe.cl: build with -DQMODE=0 -DWRITE_Q (activations quantized upfront)"
#endif

#include "bitcos_decode8.clh"

// global {N rounded to 16 * DWG, e1 - e0}, local {16 * DWG, 1}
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

// global {column blocks x WG, upper bound of the group's row tiles}
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_pmoe_gemm_i8(const __global int *meta, const __global char *Aq_all, const __global dt *SA,
        const __global uint *B2, const __global uchar *S_all, __global ct *C_all, const __global dt *Other_all,
        int G, int N, int K, int e0, int e1) {
    const int t0 = meta[NUM_EXPERTS + 1 + e0], nt = meta[NUM_EXPERTS + 1 + e1] - t0;
    if ((int)get_group_id(1) >= nt) return;
    SFC_AT(nt);
    const int tile = t0 + SFC_GY;
    int lo = e0, hi = e1 - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (meta[NUM_EXPERTS + 1 + mid] <= tile) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int row0 = meta[e];
    const int M = meta[e + 1] - row0;
    const __global char *Aq = Aq_all + (size_t)row0 * K;
    const __global uint *B = B2 + (size_t)(e - e0) * (K / 16) * N;
    const __global uchar *S = S_all + (size_t)e * E4M3_S_BYTES(K, N);
    __global ct *C = C_all + (size_t)row0 * N;
    const __global dt *Other = Other_all + (size_t)row0 * N;
    const __global ct *Bias = 0;

    // from here on, int2_moe_gemm_mt_i8 (QMODE 0) with E4M3 scales
    const int sg = get_sub_group_id();
    const int m0 = ((tile - meta[NUM_EXPERTS + 1 + e]) * WG_M + sg / WG_N) * MT_M;
    const int n0 = (SFC_GX * WG_N + sg % WG_N) * MT_N;

    float8 acc[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) acc[i][j] = 0.0f;

    for (int s = 0; s < K / GS; ++s) {
        uint w[NB][8];
        float sb[NB];
        for (int j = 0; j < NB; ++j) {
            intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)B, N * 4, K / 16, N * 4,
                    (int2)(n0 + 16 * j, s * 8), w[j]);
            sb[j] = e4m3_to_float(e4m3_byte_2d(S, N, K, n0 + 16 * j, s));
        }
#pragma unroll
        for (int i = 0; i < MB; ++i) {
            const int mr = m0 + 8 * i;
            short8 aq[4];
            ushort t[2][16];
            for (int h = 0; h < 2; ++h)
                intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)Aq, K, M, K, (int2)(s * GS / 2 + 32 * h, mr),
                        t[h]);
            for (int c = 0; c < 4; ++c) aq[c] = as_short8(vload8(0, &t[c / 2][8 * (c % 2)]));
            // rows past the segment read another row's scale; their dot is 0 and the store clips them
            const float sal = TOF(SA[(size_t)s * LDSA(G) + min(row0 + mr + (int)get_sub_group_local_id(), G - 1)]);
            const float invl = native_recip(sal);
            float inv[8];
            for (int r = 0; r < 8; ++r) inv[r] = sub_group_broadcast(invl, r);
            for (int j = 0; j < NB; ++j) {
                int8 ia = 0;
                for (int c = 0; c < 4; ++c)
                    ia = intel_sub_group_i8_i2_matrix_mad_k32(aq[c], (int2)(w[j][2 * c], w[j][2 * c + 1]), ia);
                const float8 fi = convert_float8(ia);
                for (int r = 0; r < 8; ++r) acc[i][j][r] += fi[r] * (sb[j] * inv[r]);
            }
        }
    }

    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) epi_store8x16(C, Other, Bias, M, N, m0 + 8 * i, n0 + 16 * j, acc[i][j]);
}
