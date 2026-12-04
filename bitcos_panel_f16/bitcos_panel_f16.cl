// BITCOS ternary GEMM as L3-resident int2 panels + fp16/bf16 DPAS (large M):
//
//   C[m,n] = DT( epi( sum_g (sum_{k in g} A[m,k] * code(k,n)) * SB[g,n] ) )
//
// The columns are processed in panels of NP. For each panel:
//   bitcos_to_int2_panel   decodes the BITCOS columns [p0, p0 + np) once into the int2 scratch B2
//                          (XeTLA layout, uint32 [K/16, np]); np * K / 4 bytes, sized to stay in L3
//   bitcos_panel_gemm_mt   the int2_fp16_upcvt large-M GEMM on that panel (B2 upconverted to DT in
//                          registers, DT DPAS, fp32 accumulate) writing C columns [p0, p0 + np)
// B2 is reused by all M / (WG_M * MT_M) row tiles from L3 while A is streamed once per panel, so a panel
// of int2 (8 columns per 32 bits of K) is 8x wider than an fp16 panel for the same L3 footprint.
//
//   A  : DT [M, K]   B : the sign-interleaved BITCOS buffer (common/bitcos.hpp)   SB : DT [K/128, N]
//   SR : uint [(KS-1), N] non-zeros of column n above K-slice boundary sl * SS * 128 (the decode's entry rank)
//   C  : ct [M, N] (epilogue.clh)
// Requires N % 16 == 0, K % 128 == 0, np % 16 == 0; any M.

#define TERNOCL_SELECT_KERNELS  // helpers and tile macros only from int2_fp16_upcvt.cl
#include "int2_fp16_upcvt.cl"

#ifndef SIGN_IL
#error "bitcos_panel_f16.cl: the BITCOS buffer must be sign-interleaved (-DSIGN_IL)"
#endif

#include "bitcos_decode8.clh"

// FP8S: SB is E4M3 in the step-pair layout of common/e4m3.clh (fp16 only), upconverted per column and step
#ifdef FP8S
#include "e4m3.clh"
typedef uchar sb_t;
#else
typedef dt sb_t;
#endif

// Work-item (lane, column block, K slice): global {16 * ceil(np / 16), KS}, local {16 * DWG, 1}.
// SS = 128-K steps per K slice.
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void bitcos_to_int2_panel(const __global uint *B, const __global uint *SR, __global uint *B2,
        int N, int K, int p0, int np, int SS) {
    __local uchar lut[256];
    build_lut8(lut);
    const int lane = get_sub_group_local_id();
    const int nl = get_global_id(0) - lane;  // column block within the panel
    if (nl >= np) return;
    const int nb = p0 + nl, sl = get_global_id(1);
    const int s0 = sl * SS, s1 = min(K / GS, s0 + SS);
    const size_t bw = (size_t)(K / 32) * N;
    const __global uint *signs = B + bw + N;
    const uint off = B[bw + nb + lane];
    uint rank = sl ? SR[(size_t)(sl - 1) * N + nb + lane] : 0u;
    for (int s = s0; s < s1; ++s) {
        uint w[8];
        decode_step8(lut, B, signs, off, &rank, N, K, nb, s * GS, w);
        for (int c = 0; c < 8; ++c)
            intel_sub_group_block_write(B2 + (size_t)(s * 8 + c) * np + nl, w[c]);
    }
}

// int2_fp16_upcvt_gemm_mt on panel columns [p0, p0 + np): B2 is the panel (pitch np), S / C / Other / Bias
// are the full matrices addressed at column p0 + n.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_panel_gemm_mt(const __global dt *A, const __global uint *B2, const __global sb_t *S,
        __global ct *C, EPI_ARGS, int M, int N, int K, int p0, int np) {
    const int sg = get_sub_group_id();
    const int m0 = (get_group_id(1) * WG_M + sg / WG_N) * MT_M;
    const int n0 = (get_group_id(0) * WG_N + sg % WG_N) * MT_N;
    if (n0 >= np) return;  // no barriers below

    float8 acc[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) acc[i][j] = 0.0f;

    for (int s = 0; s < K / GS; ++s) {
        uint w[NB][8];
        uint s2[NB];
        for (int j = 0; j < NB; ++j) {
            intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)B2, np * 4, K / 16, np * 4,
                    (int2)(n0 + 16 * j, s * 8), w[j]);
#ifdef FP8S
            const ushort sc = e4m3_scale_h(S, N, K, p0 + n0 + 16 * j, s);
#else
            ushort sc;
            intel_sub_group_2d_block_read_16b_1r16x1c((__global void *)S, N * 2, K / GS, N * 2,
                    (int2)(p0 + n0 + 16 * j, s), &sc);
#endif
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
            if (n0 + 16 * j >= np) break;  // uniform; past the panel are the next panel's columns
            float8 v = acc[i][j];
            __asm__ volatile("" : "+rw"(v));  // as int2_fp16_upcvt_gemm_mt: keeps the cast out of the K loop
            epi_store8x16(C, Other, Bias, M, N, m0 + 8 * i, p0 + n0 + 16 * j, v);
        }
}
