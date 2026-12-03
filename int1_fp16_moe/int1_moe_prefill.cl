// MoE prefill on 1-bit weights: tokens grouped by expert on the device (../common/moe_route.clh), then
// per-expert M-tiled GEMMs whose tile loop is int1_fp16_upcvt_gemm_mt's (../int1_fp16_upcvt), so an
// expert's weights are read once per row tile instead of once per token.
//
//   int1_moe_gemm_mt  C[p, n] = epi(Xs[p] . B_e[:, n]) for the rows p of expert e,
//                     one work-group per (column block, row tile of some expert)
//
// Gate / up / down: up = gemm(POSTOP 0), H = gemm(gate, POSTOP 1, Other = up) = silu(gate) * up,
// Y = gemm(H, down, OUT_F32). B* : uint [E, K/32, N] select masks, S* : DT [E, K/128, N].

#include "int1_fp16_upcvt.cl"

#ifndef TOPK
#define TOPK 8
#endif
#ifndef NUM_EXPERTS
#define NUM_EXPERTS 128
#endif
#define ROWS_PER_TILE (MT_M * WG_M)
#include "moe_route.clh"

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_INT1_MOE_GEMM_MT)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void int1_moe_gemm_mt(const __global int *meta, const __global dt *A_all,
        const __global uint *B_all, const __global dt *S_all, __global ct *C_all,
        const __global dt *Other_all, int N, int K) {
    const int tile = get_group_id(1);
    if (tile >= meta[2 * NUM_EXPERTS + 1]) return;
    const int e = moe_expert(meta, tile);
    const int row0 = meta[e];
    const int M = meta[e + 1] - row0;
    const __global dt *A = A_all + (size_t)row0 * K;
    const __global uint *B = B_all + (size_t)e * (K / 32) * N;
    const __global dt *S = S_all + (size_t)e * (K / GS) * N;
    __global ct *C = C_all + (size_t)row0 * N;
    const __global dt *Other = Other_all + (size_t)row0 * N;
    const __global ct *Bias = 0;

    // from here on, int1_fp16_upcvt_gemm_mt with m0 relative to the expert's rows
    const int sg = get_sub_group_id();
    const int m0 = ((tile - meta[NUM_EXPERTS + 1 + e]) * WG_M + sg / WG_N) * MT_M;
    const int n0 = (get_group_id(0) * WG_N + sg % WG_N) * MT_N;

    float8 acc[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) acc[i][j] = 0.0f;

    for (int s = 0; s < K / GS; ++s) {
        uint w[NB][WPS];
        uint s2[NB];
        for (int j = 0; j < NB; ++j) {
            intel_sub_group_2d_block_read_32b_4r16x1c((__global void *)B, N * 4,
                    K / 32, N * 4, (int2)(n0 + 16 * j, s * WPS), w[j]);
            ushort sc;
            intel_sub_group_2d_block_read_16b_1r16x1c((__global void *)S, N * 2,
                    K / GS, N * 2, (int2)(n0 + 16 * j, s), &sc);
            s2[j] = (uint)sc * 0x10001u;
        }
#pragma unroll
        for (int c2 = 0; c2 < GS / AK; ++c2) {
            ushort a[MT_M / AR][AK / 16 * AR];
            for (int i = 0; i < MT_M / AR; ++i)
                A_READ((__global void *)A, K * 2, M, K * 2,
                        (int2)(s * GS + AK * c2, m0 + AR * i), a[i]);
#pragma unroll
            for (int h = 0; h < AK / 16; ++h)
                for (int j = 0; j < NB; ++j) {
                    const int k16 = AK / 16 * c2 + h;
                    const int8 b = dq_half(w[j][k16 / 2], s2[j], k16 % 2);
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
#endif
