// MoE prefill gate+up on binary (1-bit) experts on the native int8 x int2 DPAS, E4M3 scales: per expert row tile,
// gate and up from one int8 A tile, SiLU * up in the epilogue, H in expert-sorted row order (fp16).
// The inner loop is int2_int8_gemm_mt's (../int2_via_int2_x_int8_dpas): per 128-K step and 16-column block the
// weights are loaded once (1-bit, int1_i2.clh) and expanded to int2 codes, and every 8 x 128 int8 A block feeds
// both projections; the K32 chains of the column blocks are interleaved, int32 partials rescaled per 128-group.
//
//   int2_moe_route, quant_a, int2_moe_gather_q (int2_moe_prefill_int8.cl)   routing, int8 X and its scales
//   int1_i8_moe_gate_up                                                       this kernel
//
//   Bg, Bu : uint [E][K/32, N] (int1_i2.clh layout)   Sg, Su : E4M3 step pairs per expert, value x SCALE_MUL
// Build with -DFP8S -DQMODE=0 -DWRITE_Q, NUM_EXPERTS, TOPK, MT_M (multiple of 8), MT_N, WG_M, WG_N, 256 GRF.

#include "int2_moe_prefill_int8.cl"
#include "int1_i2.clh"

#ifndef FP8S
#error "int1_i8_moe.cl: E4M3 scales, build with -DFP8S"
#endif
#if QMODE != 0
#error "int1_i8_moe.cl: build with -DQMODE=0 -DWRITE_Q (activations quantized upfront)"
#endif
#ifndef SCALE_MUL
#define SCALE_MUL 1.0f
#endif
#ifndef PF
#define PF 1  // weight prefetch distance in 128-K steps (0 = off)
#endif
#ifndef PFA
#define PFA 1  // prefetch the next step's int8 A tile
#endif

// gate/up's own row tiling (ROWS_PER_TILE of this build) from int2_moe_route's meta, so that gate/up and down
// can use different row tiles: copies the row offsets, recomputes the per-expert tile starts and the tile count
__kernel void int1_i8_moe_tiles(const __global int *meta, __global int *meta_gu) {
    const int lid = get_local_id(0);
    for (int e = lid; e <= NUM_EXPERTS; e += get_local_size(0)) meta_gu[e] = meta[e];
    if (lid == 0) {
        int t = 0;
        for (int e = 0; e < NUM_EXPERTS; ++e) {
            meta_gu[NUM_EXPERTS + 1 + e] = t;
            t += (meta[e + 1] - meta[e] + ROWS_PER_TILE - 1) / ROWS_PER_TILE;
        }
        meta_gu[2 * NUM_EXPERTS + 1] = t;
    }
}

// int2_moe_gather_q for weights in the per-column layout of the fp16 decode kernels (int1_fp8s_upcvt.cl -DSHL:
// word (kp, n) bit i = row 32 kp + 2i, bit 16 + i = row 32 kp + 2i + 1). int1_i2.clh's expansion of such a word feeds
// DPAS K position q (of 32) from row lo[q] / hi[q - 16]; the int8 rows are copied in that order, so the weights are
// read as stored (one copy for decode and prefill).
__kernel void int1_i8_moe_gather_q_pc(const __global char *Xq, const __global dt *SAt, const __global int *perm,
        __global char *Xsq, __global dt *SA, int T, int G, int K) {
    const uchar16 lo = (uchar16)(2, 6, 10, 14, 18, 22, 26, 30, 3, 7, 11, 15, 19, 23, 27, 31);
    const uchar16 hi = (uchar16)(0, 4, 8, 12, 16, 20, 24, 28, 1, 5, 9, 13, 17, 21, 25, 29);
    const int p = get_global_id(1);
    const int t = perm[p] / TOPK;
    const __global uchar *src = (const __global uchar *)Xq + (size_t)t * K;
    __global uchar *dst = (__global uchar *)Xsq + (size_t)p * K;
    for (int b = get_global_id(0); b < K / 32; b += get_global_size(0)) {
        const uchar16 a0 = vload16(2 * b, src), a1 = vload16(2 * b + 1, src);
        vstore16(shuffle2(a0, a1, lo), 2 * b, dst);
        vstore16(shuffle2(a0, a1, hi), 2 * b + 1, dst);
    }
    for (int g = get_global_id(0); g < K / GS; g += get_global_size(0))
        SA[(size_t)g * LDSA(G) + p] = SAt[(size_t)g * LDSA(T) + t];
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void int1_i8_moe_gate_up(const __global int *meta, const __global char *Xsq, const __global dt *SA,
        const __global uint *Bg_all, const __global uchar *Sg_all, const __global uint *Bu_all,
        const __global uchar *Su_all, __global dt *H_all, int G, int N, int K) {
    if ((int)get_group_id(1) >= meta[2 * NUM_EXPERTS + 1]) return;
    SFC_AT(meta[2 * NUM_EXPERTS + 1]);
    const int tile = SFC_GY;
    int lo = 0, hi = NUM_EXPERTS - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (meta[NUM_EXPERTS + 1 + mid] <= tile) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int row0 = meta[e];
    const int M = meta[e + 1] - row0;
    const size_t bo = (size_t)e * (K / 32) * N, so = (size_t)e * E4M3_S_BYTES(K, N);
    const __global uint *Bg = Bg_all + bo, *Bu = Bu_all + bo;
    const __global uchar *Sg = Sg_all + so, *Su = Su_all + so;
    const __global char *Aq = Xsq + (size_t)row0 * K;
    const int sg = get_sub_group_id();
    const int m0 = ((tile - meta[NUM_EXPERTS + 1 + e]) * WG_M + sg / WG_N) * MT_M;
    const int n0 = (SFC_GX * WG_N + sg % WG_N) * MT_N;

    float8 ag[MB][NB], au[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) ag[i][j] = au[i][j] = 0.0f;

    for (int s = 0; s < K / GS; ++s) {
        uint wg[NB][8], wu[NB][8];
        float sbg[NB], sbu[NB];
#if PF > 0
        if (s + PF < K / GS)
            for (int j = 0; j < NB; ++j) {
                i1_prefetch_step(Bg, N, K, n0 + 16 * j, s + PF);
                i1_prefetch_step(Bu, N, K, n0 + 16 * j, s + PF);
            }
#endif
#if PFA
        if (s + 1 < K / GS)
            for (int i = 0; i < MB; ++i)
                for (int h = 0; h < 2; ++h)
                    intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void *)Aq, K, M, K,
                            (int2)((s + 1) * GS / 2 + 32 * h, m0 + 8 * i));
#endif
        for (int j = 0; j < NB; ++j) {
            i1_load_step(Bg, N, K, n0 + 16 * j, s, wg[j]);
            i1_load_step(Bu, N, K, n0 + 16 * j, s, wu[j]);
            sbg[j] = e4m3_to_float_div256(e4m3_byte_2d(Sg, N, K, n0 + 16 * j, s));
            sbu[j] = e4m3_to_float_div256(e4m3_byte_2d(Su, N, K, n0 + 16 * j, s));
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
            // rows past the expert read another row's scale; their dot is 0 and the store clips them
            // the x 2^8 of the E4M3 conversion folded in here
            const float invl = native_recip(
                    TOF(SA[(size_t)s * LDSA(G) + min(row0 + mr + (int)get_sub_group_local_id(), G - 1)])) * 256.0f;
            float inv[8];
            for (int r = 0; r < 8; ++r) inv[r] = sub_group_broadcast(invl, r);
            int8 ig[NB], iu[NB];
            for (int j = 0; j < NB; ++j) ig[j] = iu[j] = 0;
            for (int c = 0; c < 4; ++c)
                for (int j = 0; j < NB; ++j) {
                    ig[j] = intel_sub_group_i8_i2_matrix_mad_k32(aq[c], (int2)(wg[j][2 * c], wg[j][2 * c + 1]), ig[j]);
                    iu[j] = intel_sub_group_i8_i2_matrix_mad_k32(aq[c], (int2)(wu[j][2 * c], wu[j][2 * c + 1]), iu[j]);
                }
            for (int j = 0; j < NB; ++j) {
                const float8 fg = convert_float8(ig[j]), fu = convert_float8(iu[j]);
                for (int r = 0; r < 8; ++r) {
#ifdef DIAG_NORESCALE  // timing diagnostic only (wrong results)
                    ag[i][j][r] += fg[r];
                    au[i][j][r] += fu[r];
#else
                    ag[i][j][r] += fg[r] * (sbg[j] * inv[r]);
                    au[i][j][r] += fu[r] * (sbu[j] * inv[r]);
#endif
                }
            }
        }
    }

    __global dt *Hs = H_all + (size_t)row0 * N;
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) {
            float8 v;
            for (int r = 0; r < 8; ++r) {
                const float g = ag[i][j][r] * SCALE_MUL;
                v[r] = g * sigmoid_x(g) * (au[i][j][r] * SCALE_MUL);
            }
            __asm__ volatile("" : "+rw"(v));  // keeps the fp16 cast out of the K loop (spills)
            epi_store8x16(Hs, 0, 0, M, N, m0 + 8 * i, n0 + 16 * j, v);
        }
}
