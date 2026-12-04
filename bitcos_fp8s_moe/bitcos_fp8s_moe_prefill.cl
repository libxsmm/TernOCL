// MoE prefill on BITCOS x E4M3-scale weights (the decode driver's sign-interleaved per-expert buffers): tokens
// grouped by expert on the device (../common/moe_route.clh), then per-expert M-tiled GEMMs whose tile loop is
// bitcos_fp8s_upcvt_gemm_mt's: per 64-k step and 16-column block the two BITCOS blocks are decoded once (FP8
// mask LUT, scale in the FP8 domain, native hf8 -> hf) and feed all MT_M/8 DPAS row blocks.
//
//   bitcos_fp8s_moe_gemm_mt  C[p, n] = epi(Xs[p] . B_e[:, n]) for the rows p of expert e,
//                            one work-group per (column block, row tile of some expert)
//
// Gate / up / down: up = gemm(POSTOP 0), H = gemm(gate, POSTOP 1, Other = up), Y = gemm(H, down, OUT_F32 or Y16).
// Build with -DSIGN_IL, MT_M, MT_N, WG_M, WG_N, 256 GRF.

#ifndef TERNOCL_SELECT_KERNELS
#define TERNOCL_SELECT_KERNELS  // none of the dense kernels; all of this file's and the routing ones
#define BITCOS_FP8S_MOE_ALL
#define TERNOCL_KERNEL_MOE_ROUTE
#define TERNOCL_KERNEL_MOE_GATHER
#define TERNOCL_KERNEL_MOE_COMBINE
#endif
#include "bitcos_fp8s_upcvt.cl"

#ifndef SIGN_IL
#error "bitcos_fp8s_moe_prefill.cl: the expert buffers are sign-interleaved, build with -DSIGN_IL"
#endif
#ifndef TOPK
#define TOPK 8
#endif
#ifndef NUM_EXPERTS
#define NUM_EXPERTS 128
#endif
#define ROWS_PER_TILE (MT_M * WG_M)
#include "moe_route.clh"

#if defined(BITCOS_FP8S_MOE_ALL) || defined(TERNOCL_KERNEL_BITCOS_FP8S_MOE_GEMM_MT)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_fp8s_moe_gemm_mt(const __global int *meta, const __global dt *A_all,
        const __global uint *B_all, const __global uint *O, const __global uchar *S_all, __global ct *C_all,
        const __global dt *Other_all, int N, int K) {
    __local uint lut[256];
    build_lut(lut);  // has a barrier: before the work-group's early exit
    const int tile = get_group_id(1);
    if (tile >= meta[2 * NUM_EXPERTS + 1]) return;
    const int e = moe_expert(meta, tile);
    const int row0 = meta[e];
    const int M = meta[e + 1] - row0;
    const __global dt *A = A_all + (size_t)row0 * K;
    const __global uint *B = B_all + O[e];
    const __global uchar *S = S_all + (size_t)e * E4M3_S_BYTES(K, N);
    __global ct *C = C_all + (size_t)row0 * N;
    const __global dt *Other = Other_all + (size_t)row0 * N;
    const __global ct *Bias = 0;

    // from here on, bitcos_fp8s_upcvt_gemm_mt with m0 relative to the expert's rows
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int m0 = ((tile - meta[NUM_EXPERTS + 1 + e]) * WG_M + sg / WG_N) * MT_M;
    const int n0 = (get_group_id(0) * WG_N + sg % WG_N) * MT_N;
    const size_t bw = (size_t)(K / 32) * N;
    const __global uint *signs = B + bw + N;

    uint off[NB], rank[NB];
    for (int j = 0; j < NB; ++j) {
        off[j] = n0 + 16 * j < N ? B[bw + n0 + 16 * j + lane] : 0u;
        rank[j] = 0u;
    }
    float8 acc[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) acc[i][j] = 0.0f;

    for (int k = 0; k < K; k += STEP) {
        ushort a[MB][4][8];
        for (int i = 0; i < MB; ++i)
            for (int c = 0; c < 4; ++c)
                intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A, K * 2, M, K * 2,
                        (int2)(k + 16 * c, m0 + 8 * i), a[i][c]);
        for (int j = 0; j < NB; ++j) {
            if (n0 + 16 * j >= N) continue;
            uint bm[2];
            intel_sub_group_2d_block_read_32b_2r16x1c((__global void *)B, N * 4, K / 32, N * 4,
                    (int2)(n0 + 16 * j, k / 32), bm);
            const ushort sw = scale_operand(e4m3_byte_2d(S, N, K, n0 + 16 * j, k / GS));
            const uint r0 = rank[j], r1 = r0 + popcount(bm[0]);
            rank[j] = r1 + popcount(bm[1]);
            const uint w0 = r0 >> 5;
            const uint3 q = GATHER_SIGNS(off[j], w0);
#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                int8 b0, b1;
                unpack_block(lut, bm[ii], sign_window(q, w0, ii ? r1 : r0), sw, &b0, &b1);
                for (int i = 0; i < MB; ++i) {
                    acc[i][j] = MAD(as_short8(vload8(0, a[i][2 * ii])), b0, acc[i][j]);
                    acc[i][j] = MAD(as_short8(vload8(0, a[i][2 * ii + 1])), b1, acc[i][j]);
                }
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
