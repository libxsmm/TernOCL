// BITCOS ternary GEMM on the s8 x s2 DPAS, activations quantized upfront (int8 per row and 128-group):
//
//   C[m,n] = DT( epi( sum_g float(sum_{k in g} q[m,k] * code(k,n)) * (SB[g,n] * (1 / SA[g,m])) ) )
//   q[m,k] = sat_int8_rte(A[m,k] * SA[g,m]),  SA[g,m] = DT(127 / absmax_g(A[m,:]))   (quant_a pre-kernel)
//
//   Aq : int8 [M, K]          SA : DT [K/128, LDSA(M)]       C : ct [M, N] (epilogue.clh)
//   B  : the sign-interleaved BITCOS buffer (common/bitcos.hpp, bitcos_interleave_signs)
//   SB : DT [K/128, N]
//
// Per 128-K step and 16-column block the BITCOS weights are decoded once into int2 codes: a 256-entry byte
// table maps (presence nibble, next four compact sign bits) to the four 2-bit codes of a 4-row group (a pdep
// to 2-bit fields), so a 32-row block is 8 byte lookups into the two B words of one k32 DPAS, which takes
// them natively. A sub-group computes an MT_M x MT_N tile: the decoded B words of its MT_N/16 column blocks
// are reused for all MT_M/8 row blocks, each int8 A block for all MT_N/16 column blocks; int32 per 128-group,
// fp32 rescale. A work-group is WG_M x WG_N sub-groups. Requires N % 16 == 0, K % 128 == 0; any M.
// SLMB: the work-group decodes its WG_N * MT_N / 16 column blocks once per 128-K step, split across all its
// sub-groups, into double-buffered SLM that every sub-group reads (one barrier per step): the decode is shared
// by the WG_M * MT_M rows of the work-group tile while each sub-group keeps a wide, int8-friendly MT_M x MT_N.

#ifndef TERNOCL_SELECT_KERNELS
#define TERNOCL_SELECT_KERNELS  // quant_a only from int2_int8_dpas.cl, plus this file's GEMM
#define TERNOCL_KERNEL_QUANT_A
#define BITCOS_I8_ALL
#endif
#include "int2_int8_dpas.cl"

#ifndef SIGN_IL
#error "bitcos_i8_dpas.cl: the BITCOS buffer must be sign-interleaved (-DSIGN_IL)"
#endif

#include "bitcos_decode8.clh"

#if defined(BITCOS_I8_ALL) || defined(TERNOCL_KERNEL_BITCOS_I8_GEMM_MT)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_i8_gemm_mt(const __global char *Aq, const __global dt *SA, const __global uint *B,
        const __global dt *SB, __global ct *C, EPI_ARGS, int M, int N, int K) {
    __local uchar lut[256];
    build_lut8(lut);
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    SFC_AT((int)get_num_groups(1));
    const int m0 = (SFC_GY * WG_M + sg / WG_N) * MT_M;
    const int n0 = (SFC_GX * WG_N + sg % WG_N) * MT_N;
    const size_t bw = (size_t)(K / 32) * N;
    const __global uint *signs = B + bw + N;

#ifdef SLMB
#define NBW (WG_N * NB)                      // column blocks of the work-group
#define NSG (WG_M * WG_N)
#define DPS ((NBW + NSG - 1) / NSG)          // blocks decoded per sub-group
    __local uint wsl[2][NBW][8 * 16];
    __local float ssl[2][NBW][16];
    const int nw0 = SFC_GX * WG_N * MT_N;
    uint offd[DPS], rankd[DPS];
    for (int d = 0; d < DPS; ++d) {
        const int bi = sg + NSG * d, nb = nw0 + 16 * bi;
        offd[d] = bi < NBW && nb < N ? B[bw + nb + lane] : 0u;
        rankd[d] = 0u;
    }
#else
    uint off[NB], rank[NB];
    for (int j = 0; j < NB; ++j) {
        off[j] = n0 + 16 * j < N ? B[bw + n0 + 16 * j + lane] : 0u;
        rank[j] = 0u;
    }
#endif
    float8 acc[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) acc[i][j] = 0.0f;

    for (int s = 0; s < K / GS; ++s) {
        uint w[NB][8];
        float sb[NB];
#ifdef SLMB
        for (int d = 0; d < DPS; ++d) {
            const int bi = sg + NSG * d, nb = nw0 + 16 * bi;
            if (bi < NBW) {  // uniform across the sub-group
                uint wd[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                float sd = 0.0f;
                if (nb < N) {
                    decode_step8(lut, B, signs, offd[d], &rankd[d], N, K, nb, s * GS, wd);
                    sd = TOF(intel_sub_group_block_read_us((const __global ushort *)(SB + (size_t)s * N + nb)));
                }
                for (int c = 0; c < 8; ++c) wsl[s & 1][bi][c * 16 + lane] = wd[c];
                ssl[s & 1][bi][lane] = sd;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < NB; ++j) {
            const int bi = (sg % WG_N) * NB + j;
            for (int c = 0; c < 8; ++c) w[j][c] = wsl[s & 1][bi][c * 16 + lane];
            sb[j] = ssl[s & 1][bi][lane];
        }
#else
        for (int j = 0; j < NB; ++j) {
            if (n0 + 16 * j < N) {  // uniform across the sub-group
                decode_step8(lut, B, signs, off[j], &rank[j], N, K, n0 + 16 * j, s * GS, w[j]);
                sb[j] = TOF(intel_sub_group_block_read_us((const __global ushort *)(SB + (size_t)s * N + n0 + 16 * j)));
            } else {
                for (int c = 0; c < 8; ++c) w[j][c] = 0u;
                sb[j] = 0.0f;
            }
        }
#endif
        // Row block i's DPAS go to int32 partials ib[i & 1][j] while row block i - 1 is rescaled from
        // ib[(i - 1) & 1]: one shared partial register would serialize every chain behind its rescale.
#ifdef PIPE_FLAT
        // pipeline over the flattened (row block, column block) order: chain q -> ib[q & 1] while q - 1 is
        // rescaled, so two int32 partials suffice for any MB x NB (wide-N tiles); the factor needs only scales
        int8 ib[2];
        float invl[2];
        short8 aq[4];
#pragma unroll
        for (int q = 0; q <= MB * NB; ++q) {
            if (q < MB * NB) {
                const int i = q / NB, j = q % NB;
                if (j == 0) {
                    const int mr = m0 + 8 * i;
                    ushort t[2][16];
                    for (int h = 0; h < 2; ++h)
                        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)Aq, K, M, K, (int2)(s * GS / 2 + 32 * h, mr), t[h]);
                    for (int c = 0; c < 4; ++c) aq[c] = as_short8(vload8(0, &t[c / 2][8 * (c % 2)]));
                    // rows >= M get inf here, but their int32 dot is 0 and the store clips them
                    invl[i & 1] = native_recip(load_sa(SA, M, K, mr, s));
                }
                int8 ia = 0;
                for (int c = 0; c < 4; ++c)
                    ia = intel_sub_group_i8_i2_matrix_mad_k32(aq[c], (int2)(w[j][2 * c], w[j][2 * c + 1]), ia);
                ib[q & 1] = ia;
            }
            if (q > 0) {
                const int i = (q - 1) / NB, j = (q - 1) % NB;
                const float8 fi = convert_float8(ib[(q - 1) & 1]);
                for (int r = 0; r < 8; ++r) acc[i][j][r] += fi[r] * (sb[j] * sub_group_broadcast(invl[i & 1], r));
            }
        }
#else
        int8 ib[2][NB];
        float8 fs[2][NB];  // sb[j] * inv[r], computed with the A load, off the DPAS -> rescale path
#pragma unroll
        for (int i = 0; i <= MB; ++i) {
            if (i < MB) {
                const int mr = m0 + 8 * i;
                ushort t[2][16];
                for (int h = 0; h < 2; ++h)
                    intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)Aq, K, M, K, (int2)(s * GS / 2 + 32 * h, mr), t[h]);
                short8 aq[4];
                for (int c = 0; c < 4; ++c) aq[c] = as_short8(vload8(0, &t[c / 2][8 * (c % 2)]));
                // rows >= M get inf here, but their int32 dot is 0 and the store clips them
                const float invl = native_recip(load_sa(SA, M, K, mr, s));
                for (int j = 0; j < NB; ++j)
                    for (int r = 0; r < 8; ++r) fs[i & 1][j][r] = sb[j] * sub_group_broadcast(invl, r);
                for (int j = 0; j < NB; ++j) {
                    int8 ia = 0;
                    for (int c = 0; c < 4; ++c)
                        ia = intel_sub_group_i8_i2_matrix_mad_k32(aq[c], (int2)(w[j][2 * c], w[j][2 * c + 1]), ia);
                    ib[i & 1][j] = ia;
                }
            }
            if (i > 0) {
                const int p = (i - 1) & 1;
                for (int j = 0; j < NB; ++j) {
                    const float8 fi = convert_float8(ib[p][j]);
                    for (int r = 0; r < 8; ++r) acc[i - 1][j][r] += fi[r] * fs[p][j][r];
                }
            }
        }
#endif
    }

    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) {
            float8 v = acc[i][j];
            __asm__ volatile("" : "+rw"(v));  // keeps IGC from folding the store conversion into the K loop
            epi_store8x16(C, Other, Bias, M, N, m0 + 8 * i, n0 + 16 * j, v);
        }
}
#endif
