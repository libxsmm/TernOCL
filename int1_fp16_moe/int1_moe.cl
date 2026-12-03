// MoE expert GEMVs on the 1-bit x fp16 up-convert kernel (../int1_fp16_upcvt/int1_fp16_upcvt.cl): the
// launches of int2_moe.cl, with that file's load_b / step (predicated-select decode into the DPAS operand,
// inline vISA) unchanged.
//
//   ids : int [G], G = T * TOPK; row g belongs to token g / TOPK
//   B*  : uint [E, K/32, N] select masks per projection (int1_fp16_upcvt layout), S* : DT [E, K/128, N]
//
//   int1_moe_gate_up:  H[g, n] = silu(x_t . gate_e[:, n]) * (x_t . up_e[:, n]),  x_t = X[g / TOPK]
//   int1_moe_down:     Y[g, n] = rw[g] * (H[g] . down_e[:, n])                    (fp32)
//   int1_moe_reduce:   O[t, n] = sum_j Y[t * TOPK + j, n]
//   int1_moe_down_sum: down + reduce in one launch
//
// Knobs NSG_N, LS, U (and BR) as the dense GEMV; SGM is 1. Requires N % 16 == 0 and K % 128 == 0.

#define SGM 1
#include "int1_fp16_upcvt.cl"

#ifndef TOPK
#define TOPK 8
#endif

inline float moe_dot1(const __global dt *A, const __global uint *B, const __global dt *S,
        int N, int K, int n0, int s_begin, int s_end) {
    float acc = 0.0f;
    int s = s_begin;
    for (; s + U <= s_end; s += U) {
        uint w[U][WPS];
        uint sc[U];
        ushort8 ar[U][1];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            load_b(B, N, K, n0, s + u, w[u]);
            sc[u] = intel_sub_group_block_read_us((const __global ushort *)(S + (size_t)(s + u) * N + n0));
            ar[u][0] = intel_sub_group_block_read_us8((const __global ushort *)(A + (s + u) * GS));
        }
#pragma unroll
        for (int u = 0; u < U; ++u) acc = step(acc, w[u], sc[u], ar[u]);
    }
    for (; s < s_end; ++s) {
        uint w[WPS];
        load_b(B, N, K, n0, s, w);
        const uint sc = intel_sub_group_block_read_us((const __global ushort *)(S + (size_t)s * N + n0));
        ushort8 ar[1];
        ar[0] = intel_sub_group_block_read_us8((const __global ushort *)(A + s * GS));
        acc = step(acc, w, sc, ar);
    }
    return acc;
}

inline bool moe_reduce_ls(__local float *red, float *acc, int sgk, int sgn, int lane) {
#if LS > 1
    if (sgk > 0) red[((sgk - 1) * NSG_N + sgn) * SG_N + lane] = *acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgk > 0) return false;
    for (int j = 0; j < LS - 1; ++j) *acc += red[(j * NSG_N + sgn) * SG_N + lane];
#endif
    return true;
}

#define MOE_PROLOGUE                                        \
    const int lane = get_sub_group_local_id();              \
    const int sg = get_sub_group_id();                      \
    const int sgn = sg % NSG_N;                             \
    const int sgk = sg / NSG_N;                             \
    const int n0 = (get_group_id(0) * NSG_N + sgn) * SG_N;  \
    const int nsteps = K / GS;                              \
    const int per = (nsteps + LS - 1) / LS;                 \
    const int s_begin = sgk * per;                          \
    const int s_end = min(nsteps, s_begin + per);

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_INT1_MOE_GATE_UP)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(SG_N * NSG_N * LS, 1, 1)))
__kernel void int1_moe_gate_up(const __global int *ids, const __global dt *X,
        const __global uint *Bg, const __global dt *Sg, const __global uint *Bu, const __global dt *Su,
        __global dt *H, int N, int K) {
    MOE_PROLOGUE
    const int g = get_group_id(1);
    const size_t e = (size_t)ids[g];
    float ag = 0.0f, au = 0.0f;
    if (n0 < N) {
        const __global dt *x = X + (size_t)(g / TOPK) * K;
        ag = moe_dot1(x, Bg + e * (K / 32) * N, Sg + e * nsteps * N, N, K, n0, s_begin, s_end);
        au = moe_dot1(x, Bu + e * (K / 32) * N, Su + e * nsteps * N, N, K, n0, s_begin, s_end);
    }
#if LS > 1
    __local float red_g[(LS - 1) * NSG_N * SG_N];
    __local float red_u[(LS - 1) * NSG_N * SG_N];
    moe_reduce_ls(red_g, &ag, sgk, sgn, lane);
    if (!moe_reduce_ls(red_u, &au, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    H[(size_t)g * N + n0 + lane] = TO_DT(ag * sigmoid_x(ag) * au);
}
#endif

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_INT1_MOE_DOWN)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(SG_N * NSG_N * LS, 1, 1)))
__kernel void int1_moe_down(const __global int *ids, const __global dt *H, const __global dt *RW,
        const __global uint *B, const __global dt *S, __global float *Y, int N, int K) {
    MOE_PROLOGUE
    const int g = get_group_id(1);
    const size_t e = (size_t)ids[g];
    float acc = 0.0f;
    if (n0 < N)
        acc = moe_dot1(H + (size_t)g * K, B + e * (K / 32) * N, S + e * nsteps * N, N, K, n0, s_begin, s_end);
#if LS > 1
    __local float red[(LS - 1) * NSG_N * SG_N];
    if (!moe_reduce_ls(red, &acc, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    Y[(size_t)g * N + n0 + lane] = acc * TOF(RW[g]);
}
#endif

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_INT1_MOE_REDUCE)
__kernel void int1_moe_reduce(const __global float *Y, __global dt *O, int N) {
    const int n = get_global_id(0);
    const int t = get_global_id(1);
    if (n >= N) return;
    float s = 0.0f;
    for (int j = 0; j < TOPK; ++j) s += Y[((size_t)t * TOPK + j) * N + n];
    O[(size_t)t * N + n] = TO_DT(s);
}
#endif

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_INT1_MOE_DOWN_SUM)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(SG_N * NSG_N * LS, 1, 1)))
__kernel void int1_moe_down_sum(const __global int *ids, const __global dt *H, const __global dt *RW,
        const __global uint *B, const __global dt *S, __global dt *O, int N, int K) {
    MOE_PROLOGUE
    const int t = get_group_id(1);
    float acc = 0.0f;
    if (n0 < N)
        for (int j = 0; j < TOPK; ++j) {
            const int g = t * TOPK + j;
            const size_t e = (size_t)ids[g];
            acc += TOF(RW[g]) * moe_dot1(H + (size_t)g * K, B + e * (K / 32) * N, S + e * nsteps * N,
                    N, K, n0, s_begin, s_end);
        }
#if LS > 1
    __local float red[(LS - 1) * NSG_N * SG_N];
    if (!moe_reduce_ls(red, &acc, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    O[(size_t)t * N + n0 + lane] = TO_DT(acc);
}
#endif
