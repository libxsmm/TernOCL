// Bonsai 2 27B (qwen35, PQ2_0 ternary + Prism Hadamard) single-token decode megakernel for Xe2.
// One persistent launch per token: G work-groups of WG threads, grid barriers between phases.
// GEMVs reuse TernOCL's int2 decode (dq_word inline vISA + fp16 DPAS step) on a tiled, swizzled
// weight layout; every sub-group streams an equal contiguous slice of tiles and combines partial
// column sums with fp32 atomics.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define TERNOCL_SELECT_KERNELS
#define SGM 1
#include "int2_fp16_upcvt.cl"
#include "model.h"

#ifndef WG
#define WG 1024
#endif
#define NSG (WG / 16)
#ifndef PRE
#define PRE 2
#endif
#ifndef UL
#define UL 1
#endif
#ifndef PF
#define PF 0
#endif
#define EPS 1e-6f
#define ROPE_BASE 10000000.0f

#define F32(p) ((__global float *)(p))
#define CF32(p) ((const __global float *)(p))

inline float mk_silu(float x) { return x / (1.0f + exp(-x)); }
inline float mk_sigmoid(float x) { return 1.0f / (1.0f + exp(-x)); }

// ---------------------------------------------------------------- grid barrier
#ifdef TS
ulong __attribute__((overloadable)) intel_get_cycle_counter(void);
#endif
inline void gsync_(volatile __global atomic_uint *ctr, uint *target, __global ulong *ts, int *k) {
    *target += get_num_groups(0);
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
#ifdef TS
    if (get_local_id(0) == 0) ts[(*k) * 64 + get_group_id(0)] = intel_get_cycle_counter();
#endif
    if (get_local_id(0) == 0) {
        atomic_fetch_add_explicit(ctr, 1u, memory_order_release, memory_scope_device);
        while ((int)(atomic_load_explicit(ctr, memory_order_acquire, memory_scope_device) - *target) < 0) {
        }
    }
#ifdef SYNC_DEV_BARRIER
    work_group_barrier(CLK_GLOBAL_MEM_FENCE | CLK_LOCAL_MEM_FENCE, memory_scope_device);
#else
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
#endif
#ifdef TS
    if (get_local_id(0) == 0) ts[(*k) * 64 + 32 + get_group_id(0)] = intel_get_cycle_counter();
#endif
    ++*k;
}
#define gsync(c, t) gsync_(c, t, tsb, &tsk)

// ---------------------------------------------------------------- flat int2 GEMV
inline int sg_T(void) { return get_num_groups(0) * NSG; }
inline int sg_t(void) { return get_group_id(0) * NSG + get_sub_group_id(); }

inline void frange(const mat_t mt, int *j0, int *j1) {
    const long total = (long)(mt.N / 16) * (mt.K / GS);
    const int T = sg_T(), t = sg_t();
    *j0 = (int)(total * t / T);
    *j1 = (int)(total * (t + 1) / T);
}
#define PHYS(j) ((size_t)((j) - j0) * T + t)

inline void ld_tile(const __global uint *B, const __global ushort *S, size_t p, uint *w, uint *sc) {
    uint8 t_ = intel_sub_group_block_read8(B + p * 128);
    w[0] = t_.s0; w[1] = t_.s1; w[2] = t_.s2; w[3] = t_.s3;
    w[4] = t_.s4; w[5] = t_.s5; w[6] = t_.s6; w[7] = t_.s7;
    *sc = intel_sub_group_block_read_us(S + p * 16);
}

// issue this sub-group's first PRE tiles of mt (consumed by frun after the next grid barrier)
inline void fpre(const mat_t mt, uint pw[PRE][8], uint ps[PRE]) {
    int j0, j1;
    frange(mt, &j0, &j1);
    const int T = sg_T(), t = sg_t();
#pragma unroll
    for (int i = 0; i < PRE; ++i)
        if (j0 + i < j1) ld_tile((const __global uint *)mt.B, (const __global ushort *)mt.S, PHYS(j0 + i), pw[i], &ps[i]);
#if PF > 0
    for (int i = PRE; i < PRE + PF; ++i)
        if (j0 + i < j1) {
#ifdef PF2D
            const int ntl = (int)((((long)(mt.N / 16) * (mt.K / GS)) + T - 1) / T) * T;
            intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)mt.B, 64, ntl * 8, 64, (int2)(0, (int)PHYS(j0 + i) * 8));
#else
            prefetch((const __global uint *)mt.B + PHYS(j0 + i) * 128 + get_sub_group_local_id() * 8, 8);
#endif
        }
#endif
}

inline float ftile(float acc, const __local half *a, const __private uint *w, uint sc, int j, int j1, int nsteps,
                   __global float *out) {
    const int lane = get_sub_group_local_id();
    const int cb = j / nsteps, s = j - cb * nsteps;
    const __local ushort *ap = (const __local ushort *)a + s * GS + lane;
    ushort8 ar[1];
    ar[0] = (ushort8)(ap[0], ap[16], ap[32], ap[48], ap[64], ap[80], ap[96], ap[112]);
    acc = step(acc, w, sc, ar);
    if (s == nsteps - 1 || j == j1 - 1) {
        atomic_fetch_add_explicit((volatile __global atomic_float *)(out + cb * 16 + lane), acc, memory_order_relaxed,
                                  memory_scope_device);
        acc = 0.0f;
    }
    return acc;
}

// out[n] += sum_k a[k] * W[n, k] (out pre-zeroed or residual)
inline void frun(const __local half *a, const mat_t mt, __global float *out, uint pw[PRE][8], uint ps[PRE]) {
#ifdef NO_GEMV
    return;
#endif
    int j0, j1;
    frange(mt, &j0, &j1);
    const int T = sg_T(), t = sg_t();
    const int nsteps = mt.K / GS;
    const __global uint *B = (const __global uint *)mt.B;
    const __global ushort *S = (const __global ushort *)mt.S;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < PRE; ++i)
        if (j0 + i < j1) acc = ftile(acc, a, pw[i], ps[i], j0 + i, j1, nsteps, out);
    for (int j = j0 + PRE; j < j1; j += UL) {
        uint w[UL][8], sc[UL];
#pragma unroll
        for (int u = 0; u < UL; ++u)
            if (j + u < j1) ld_tile(B, S, PHYS(j + u), w[u], &sc[u]);
#pragma unroll
        for (int u = 0; u < UL; ++u)
            if (j + u < j1) acc = ftile(acc, a, w[u], sc[u], j + u, j1, nsteps, out);
    }
}

// ---------------------------------------------------------------- Hadamard (1024-blocks)
// v[m] holds element m*16 + lane of the block; unnormalized Sylvester-Walsh transform in place
inline void fwht1024(float v[64]) {
#ifdef NO_FWHT
    return;
#endif
    const uint lane = get_sub_group_local_id();
#pragma unroll
    for (int b = 1; b < 16; b <<= 1) {
        const bool hi = (lane & b) != 0;
#pragma unroll
        for (int m = 0; m < 64; ++m) {
            const float o = sub_group_shuffle_xor(v[m], b);
            v[m] = hi ? o - v[m] : v[m] + o;
        }
    }
#pragma unroll
    for (int b = 1; b < 64; b <<= 1)
#pragma unroll
        for (int m = 0; m < 64; ++m)
            if (!(m & b)) {
                const float x0 = v[m], x1 = v[m | b];
                v[m] = x0 + x1;
                v[m | b] = x0 - x1;
            }
}

