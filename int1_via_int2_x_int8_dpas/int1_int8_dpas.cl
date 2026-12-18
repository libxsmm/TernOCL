// Binary (1-bit) weights x int8 activations on the native s8 x s2 DPAS (intel_sub_group_i8_i2_matrix_mad_k32),
// E4M3 (or DT) scales. Same operation as ../int2_via_int2_x_int8_dpas/int2_int8_dpas.cl with B in {+1, -1}:
//
//   C[m,n] = DT( sum_g  float(sum_{k in g} q[m,k] * b[k,n]) * (SB[g,n] * (1 / SA[g,m])) )
//
//   B : uint32 [K/32, N], 1 bit per weight in the int1_i2.clh layout (expanded in registers to the int2 operand)
//   A, SA, Aq, SB, C, QMODE, FP8S, epilogues: as int2_int8_dpas.cl (quant_a and the helpers come from there)
//
//   int1_int8_gemv     small M: SGM, NSG_N, LS, U as int2_int8_gemv
//   int1_int8_gemm_mt  large M: MT_M, MT_N, WG_M, WG_N as int2_int8_gemm_mt, + weight / A prefetch (PF, PFA)

// Kernel selection as in int2_int8_dpas.cl: all kernels of this file by default (none of int2_int8_dpas.cl's GEMMs).
#ifndef TERNOCL_SELECT_KERNELS
#define TERNOCL_SELECT_KERNELS
#define TERNOCL_KERNEL_QUANT_A
#define TERNOCL_KERNEL_INT1_INT8_GEMV
#define TERNOCL_KERNEL_INT1_INT8_GEMM_MT
#endif
#include "int2_int8_dpas.cl"
#include "int1_i2.clh"

#ifndef PF
#define PF 1  // GEMM: weight prefetch distance in 128-K steps (0 = off)
#endif
#ifndef PFA
#define PFA 1  // GEMM: prefetch the next step's int8 A tile (QMODE 0)
#endif

#ifdef TERNOCL_KERNEL_INT1_INT8_GEMV
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void int1_int8_gemv(const __global dt *A, const __global char *Aq,
        const __global dt *SA, const __global uint *B,
        const __global sbt *SB, __global ct *C, EPI_ARGS, int M, int N, int K) {
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int sgn = sg % NSG_N;
    const int sgk = sg / NSG_N;
    const int n0 = (get_group_id(0) * NSG_N + sgn) * 16;
    const int m0 = get_group_id(1) * SGM;

    const int nsteps = K / GS;
    const int per = (nsteps + LS - 1) / LS;
    const int s_begin = sgk * per;
    const int s_end = min(nsteps, s_begin + per);

    fa_t acc = 0.0f;
    if (n0 < N) {
        int s = s_begin;
        for (; s + U <= s_end; s += U) {
            uint w[U][8];
            float sb[U];
            a_t aq[U][4];
            float inv[U][SGM];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                i1_load_step(B, N, K, n0, s + u, w[u]);
                sb[u] = SB_ROW(s + u);
                load_a(A, Aq, SA, M, K, m0, s + u, aq[u], inv[u]);
            }
#pragma unroll
            for (int u = 0; u < U; ++u) acc = step(acc, w[u], sb[u], aq[u], inv[u]);
        }
        for (; s < s_end; ++s) {
            uint w[8];
            a_t aq[4];
            float inv[SGM];
            i1_load_step(B, N, K, n0, s, w);
            const float sb = SB_ROW(s);
            load_a(A, Aq, SA, M, K, m0, s, aq, inv);
            acc = step(acc, w, sb, aq, inv);
        }
    }

#if LS > 1
    __local float red[(LS - 1) * NSG_N * SGM * 16];
    if (sgk > 0) {
        __local float *dst = red + (((sgk - 1) * NSG_N + sgn) * SGM) * 16;
        for (int r = 0; r < SGM; ++r) dst[r * 16 + lane] = EL(acc, r);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgk > 0) return;
    for (int j = 0; j < LS - 1; ++j) {
        const __local float *src = red + ((j * NSG_N + sgn) * SGM) * 16;
        for (int r = 0; r < SGM; ++r) EL(acc, r) += src[r * 16 + lane];
    }
#endif

    if (n0 >= N) return;
    for (int r = 0; r < SGM; ++r)
        if (m0 + r < M) {
            const size_t i = (size_t)(m0 + r) * N + n0 + lane;
            C[i] = CT_STORE(epi(EL(acc, r), epi_in(Other, Bias, i, n0 + lane)));
        }
}
#endif

#ifdef TERNOCL_KERNEL_INT1_INT8_GEMM_MT
#ifdef FP8S
#define SB_ROWS ((K / GS + 1) / 2)
#define SB_Y(s) ((s) / 2)
#define SB_CVT(t, s) e4m3_to_float_div256(((uint)(t) >> (8 * ((s) & 1))) & 0xffu)
#define INV_FOLD 256.0f
#else
#define SB_ROWS (K / GS)
#define SB_Y(s) (s)
#define SB_CVT(t, s) TOF(t)
#define INV_FOLD 1.0f
#endif

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void int1_int8_gemm_mt(const __global dt *A, const __global char *Aq,
        const __global dt *SA, const __global uint *B,
        const __global sbt *SB, __global ct *C, EPI_ARGS, int M, int N, int K) {
    const int sg = get_sub_group_id();
    SFC_AT((int)get_num_groups(1));
    const int m0 = (SFC_GY * WG_M + sg / WG_N) * MT_M;
    const int n0 = (SFC_GX * WG_N + sg % WG_N) * MT_N;

    float8 acc[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) acc[i][j] = 0.0f;

    for (int s = 0; s < K / GS; ++s) {
#if PF > 0
        if (s + PF < K / GS)
            for (int j = 0; j < NB; ++j) i1_prefetch_step(B, N, K, n0 + 16 * j, s + PF);
#endif
#if PFA && QMODE == 0
        if (s + 1 < K / GS)
            for (int i = 0; i < MB; ++i)
                for (int h = 0; h < 2; ++h)
                    intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void *)Aq, K, M, K,
                            (int2)((s + 1) * GS / 2 + 32 * h, m0 + 8 * i));
#endif
        uint w[NB][8];
        float sb[NB];
        for (int j = 0; j < NB; ++j) i1_load_step(B, N, K, n0 + 16 * j, s, w[j]);
        {
            ushort t[NB];
            for (int j = 0; j < NB; j += 2) {
                if (j + 1 < NB)
                    intel_sub_group_2d_block_read_16b_1r16x2c((__global void *)SB, N * 2, SB_ROWS, N * 2,
                            (int2)(n0 + 16 * j, SB_Y(s)), &t[j]);
                else
                    intel_sub_group_2d_block_read_16b_1r16x1c((__global void *)SB, N * 2, SB_ROWS, N * 2,
                            (int2)(n0 + 16 * j, SB_Y(s)), &t[j]);
            }
            for (int j = 0; j < NB; ++j) sb[j] = SB_CVT(t[j], s);
        }
#pragma unroll
        for (int i = 0; i < MB; ++i) {
            const int mr = m0 + 8 * i;
            short8 aq[4];
            float inv[8];
#if QMODE == 0
            ushort t[2][16];
            for (int h = 0; h < 2; ++h)
                intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)Aq, K, M, K,
                        (int2)(s * GS / 2 + 32 * h, mr), t[h]);
            for (int c = 0; c < 4; ++c) aq[c] = as_short8(vload8(0, &t[c / 2][8 * (c % 2)]));
            const float sal = load_sa(SA, M, K, mr, s);
            const float invl = native_recip(sal) * INV_FOLD;  // rows >= M: dot 0, store clipped
            for (int r = 0; r < 8; ++r) inv[r] = sub_group_broadcast(invl, r);
#else
            uint a[4][8];
            for (int c = 0; c < 4; ++c)
                intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)A, K * 2, M,
                        K * 2, (int2)(s * GS / 2 + 16 * c, mr), a[c]);
            const float sal = load_sa(SA, M, K, mr, s);
            for (int c = 0; c < 4; ++c) aq[c] = quant8x32(vload8(0, a[c]), sal);
            const float invl = native_recip(sal) * INV_FOLD;
            for (int r = 0; r < 8; ++r) inv[r] = sub_group_broadcast(invl, r);
#endif
            int8 ia[NB];
            for (int j = 0; j < NB; ++j) ia[j] = 0;
            for (int c = 0; c < 4; ++c)
                for (int j = 0; j < NB; ++j)
                    ia[j] = intel_sub_group_i8_i2_matrix_mad_k32(aq[c], (int2)(w[j][2 * c], w[j][2 * c + 1]), ia[j]);
            for (int j = 0; j < NB; ++j) {
                const float8 fi = convert_float8(ia[j]);
                for (int r = 0; r < 8; ++r) acc[i][j][r] += fi[r] * (sb[j] * inv[r]);
            }
        }
    }

    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j)
            epi_store8x16(C, Other, Bias, M, N, m0 + 8 * i, n0 + 16 * j, acc[i][j]);
}
#endif
