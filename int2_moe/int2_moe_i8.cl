// MoE expert GEMVs on the int2 x int8 DPAS GEMV (int2_int8_dpas.cl): the launches of
// int2_moe.cl on the same weights (uint [E, K/16, N] 2-bit codes, DT scales [E, K/128, N]),
// but the codes go into the DPAS natively (s8 x s2) instead of being up-converted to fp16.
// Activations are quantized per (row, 128-group) inside the GEMV: each sub-group takes the
// absmax of its 128-element A slice with one sub-group reduction, SA = DT(127 / absmax) as
// quant_a, so no pre-kernel is needed for X nor for H.
//
//   int2_moe_i8_gate_up: H[g, n] = silu(x_t . gate_e[:, n]) * (x_t . up_e[:, n]),  x_t = X[g / TOPK]
//   int2_moe_i8_down:    Y[g, n] = rw[g] * (H[g] . down_e[:, n])                    (fp32)
//   int2_moe_i8_reduce:  O[t, n] = sum_j Y[t * TOPK + j, n]
//   int2_moe_i8_down_sum: down + reduce in one launch
//
// Knobs NSG_N, LS, U as the dense GEMV. Requires N % 16 == 0 and K % 128 == 0.

#define SGM 1
#include "int2_int8_dpas.cl"

#ifndef TOPK
#define TOPK 8
#endif

// A[s*128 .. s*128+128) as int8 pairs (aq[c] = K 32c + 2 lane, +1), returns 1 / SA
inline float quant_step(const __global dt *A, int s, short *aq) {
    const uint4 v = intel_sub_group_block_read4((const __global uint *)(A + s * GS));
    float mx = 0.0f;
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const float2 f = fabs(TOF2(v[c]));
        mx = fmax(mx, fmax(f.s0, f.s1));
    }
    mx = sub_group_reduce_max(mx);
    const float sa = TOF(TO_DT(127.0f / fmax(mx, EPS)));
#pragma unroll
    for (int c = 0; c < 4; ++c) aq[c] = q2(v[c], sa);
    return native_recip(sa);
}

inline float moe_dot_i8(const __global dt *A, const __global uint *B, const __global dt *SB,
        int N, int K, int n0, int s_begin, int s_end) {
    float acc = 0.0f;
    int s = s_begin;
    for (; s + U <= s_end; s += U) {
        uint w[U][8];
        float sb[U];
        short aq[U][4];
        float inv[U][1];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)B, N * 4, K / 16, N * 4,
                    (int2)(n0, (s + u) * 8), w[u]);
            sb[u] = TOF(intel_sub_group_block_read_us((const __global ushort *)(SB + (size_t)(s + u) * N + n0)));
            inv[u][0] = quant_step(A, s + u, aq[u]);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) acc = step(acc, w[u], sb[u], aq[u], inv[u]);
    }
    for (; s < s_end; ++s) {
        uint w[8];
        short aq[4];
        float inv[1];
        intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)B, N * 4, K / 16, N * 4, (int2)(n0, s * 8), w);
        const float sb = TOF(intel_sub_group_block_read_us((const __global ushort *)(SB + (size_t)s * N + n0)));
        inv[0] = quant_step(A, s, aq);
        acc = step(acc, w, sb, aq, inv);
    }
    return acc;
}

inline bool moe_reduce_ls(__local float *red, float *acc, int sgk, int sgn, int lane) {
#if LS > 1
    if (sgk > 0) red[((sgk - 1) * NSG_N + sgn) * 16 + lane] = *acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgk > 0) return false;
    for (int j = 0; j < LS - 1; ++j) *acc += red[(j * NSG_N + sgn) * 16 + lane];
#endif
    return true;
}

#define MOE_PROLOGUE                                        \
    const int lane = get_sub_group_local_id();              \
    const int sg = get_sub_group_id();                      \
    const int sgn = sg % NSG_N;                             \
    const int sgk = sg / NSG_N;                             \
    const int n0 = (get_group_id(0) * NSG_N + sgn) * 16;    \
    const int nsteps = K / GS;                              \
    const int per = (nsteps + LS - 1) / LS;                 \
    const int s_begin = sgk * per;                          \
    const int s_end = min(nsteps, s_begin + per);

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_INT2_MOE_I8_GATE_UP)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void int2_moe_i8_gate_up(const __global int *ids, const __global dt *X,
        const __global uint *Bg, const __global dt *Sg, const __global uint *Bu, const __global dt *Su,
        __global dt *H, int N, int K) {
    MOE_PROLOGUE
    const int g = get_group_id(1);
    const size_t e = (size_t)ids[g];
    float ag = 0.0f, au = 0.0f;
    if (n0 < N) {
        const __global dt *x = X + (size_t)(g / TOPK) * K;
        ag = moe_dot_i8(x, Bg + e * (K / 16) * N, Sg + e * nsteps * N, N, K, n0, s_begin, s_end);
        au = moe_dot_i8(x, Bu + e * (K / 16) * N, Su + e * nsteps * N, N, K, n0, s_begin, s_end);
    }
#if LS > 1
    __local float red_g[(LS - 1) * NSG_N * 16];
    __local float red_u[(LS - 1) * NSG_N * 16];
    moe_reduce_ls(red_g, &ag, sgk, sgn, lane);
    if (!moe_reduce_ls(red_u, &au, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    H[(size_t)g * N + n0 + lane] = TO_DT(ag * sigmoid_x(ag) * au);
}
#endif

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_INT2_MOE_I8_DOWN)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void int2_moe_i8_down(const __global int *ids, const __global dt *H, const __global dt *RW,
        const __global uint *B, const __global dt *S, __global float *Y, int N, int K) {
    MOE_PROLOGUE
    const int g = get_group_id(1);
    const size_t e = (size_t)ids[g];
    float acc = 0.0f;
    if (n0 < N)
        acc = moe_dot_i8(H + (size_t)g * K, B + e * (K / 16) * N, S + e * nsteps * N, N, K, n0, s_begin, s_end);
#if LS > 1
    __local float red[(LS - 1) * NSG_N * 16];
    if (!moe_reduce_ls(red, &acc, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    Y[(size_t)g * N + n0 + lane] = acc * TOF(RW[g]);
}
#endif

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_INT2_MOE_I8_REDUCE)
__kernel void int2_moe_i8_reduce(const __global float *Y, __global dt *O, int N) {
    const int n = get_global_id(0);
    const int t = get_global_id(1);
    if (n >= N) return;
    float s = 0.0f;
    for (int j = 0; j < TOPK; ++j) s += Y[((size_t)t * TOPK + j) * N + n];
    O[(size_t)t * N + n] = TO_DT(s);
}
#endif

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_INT2_MOE_I8_DOWN_SUM)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void int2_moe_i8_down_sum(const __global int *ids, const __global dt *H, const __global dt *RW,
        const __global uint *B, const __global dt *S, __global dt *O, int N, int K) {
    MOE_PROLOGUE
    const int t = get_group_id(1);
    float acc = 0.0f;
    if (n0 < N)
        for (int j = 0; j < TOPK; ++j) {
            const int g = t * TOPK + j;
            const size_t e = (size_t)ids[g];
            acc += TOF(RW[g]) * moe_dot_i8(H + (size_t)g * K, B + e * (K / 16) * N, S + e * nsteps * N,
                    N, K, n0, s_begin, s_end);
        }
#if LS > 1
    __local float red[(LS - 1) * NSG_N * 16];
    if (!moe_reduce_ls(red, &acc, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    O[(size_t)t * N + n0 + lane] = TO_DT(acc);
}
#endif
