// Micro-benchmarks for the Bonsai megakernel on Xe2 (B70):
//  barrier_bench : device-wide barrier latency in a persistent kernel
//  gemv_seq      : persistent sequence of TernOCL int2 GEMVs with grid barriers between
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Reuse the tuned TernOCL decode helpers (dq_word inline vISA, load_b, step), no kernels.
#define TERNOCL_SELECT_KERNELS
#define SGM 1
#ifndef U
#define U 2
#endif
#include "int2_fp16_upcvt.cl"

#ifndef WG
#define WG 512
#endif
#define NSG (WG / 16)

#ifdef TILED
// tile layout: [N/16][K/128] tiles of 8x16 words (row r of the tile = lane-contiguous 16 words),
// scales [N/16][K/128][16]
#define LDB(B, N, K, n0, s, w)                                                                         \
    do {                                                                                               \
        uint8 t_ = intel_sub_group_block_read8(B + ((size_t)((n0) / 16) * ((K) / GS) + (s)) * 128);    \
        w[0] = t_.s0; w[1] = t_.s1; w[2] = t_.s2; w[3] = t_.s3;                                        \
        w[4] = t_.s4; w[5] = t_.s5; w[6] = t_.s6; w[7] = t_.s7;                                        \
    } while (0)
#define LDS(S, N, K, n0, s) \
    intel_sub_group_block_read_us((const __global ushort *)(S + ((size_t)((n0) / 16) * ((K) / GS) + (s)) * 16))
#else
#define LDB(B, N, K, n0, s, w) load_b(B, N, K, n0, s, w)
#define LDS(S, N, K, n0, s) intel_sub_group_block_read_us((const __global ushort *)(S + (size_t)(s) * N + (n0)))
#endif

inline void grid_sync(volatile __global atomic_uint *ctr, uint *target, uint nwg) {
    *target += nwg;
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
    if (get_local_id(0) == 0) {
        atomic_fetch_add_explicit(ctr, 1u, memory_order_release, memory_scope_device);
        while ((int)(atomic_load_explicit(ctr, memory_order_acquire, memory_scope_device) - *target) < 0) {
        }
    }
#ifdef SYNC_DEV_BARRIER
    work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_device);
#else
    barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
#endif
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void barrier_bench(volatile __global atomic_uint *ctr, int iters, __global uint *sink) {
    uint target = 0;
    const uint nwg = get_num_groups(0);
    for (int i = 0; i < iters; ++i) grid_sync(ctr, &target, nwg);
    if (get_global_id(0) == 0) sink[0] = target;
}

typedef struct {
    ulong B, S, a, out;  // uint codes [K/16,N], half scales [K/128,N], half a[K], float out[N]
    int N, K, nsgn, pad;
} gemv_op_t;

// One GEMV over the whole grid: WG task = 16*nsgn columns, NSG/nsgn sub-groups split K.
inline void gemv_grid(const __local half *a, const __global uint *B, const __global half *S, __global float *out,
                      int N, int K, int nsgn, __local float *red) {
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int ls = NSG / nsgn;
    const int sgn = sg % nsgn, sgk = sg / nsgn;
    const int nsteps = K / GS;
    const int per = (nsteps + ls - 1) / ls;
    const int s_begin = sgk * per, s_end = min(nsteps, s_begin + per);
    const int ntask = (N / 16 + nsgn - 1) / nsgn;
    for (int t = get_group_id(0); t < ntask; t += get_num_groups(0)) {
        const int n0 = (t * nsgn + sgn) * 16;
#ifdef PFN
        {
            const int tn = t + get_num_groups(0);
            const int nn0 = (tn * nsgn + sgn) * 16;
            if (tn < ntask && nn0 < N)
                for (int s = s_begin; s < s_end; ++s)
                    intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)B, N * 4, K / 16, N * 4,
                                                                  (int2)(nn0, s * 8));
        }
#endif
        float acc = 0.0f;
        if (n0 < N) {
            int s = s_begin;
            for (; s + U <= s_end; s += U) {
                uint w[U][8];
                uint sc[U];
                ushort8 ar[U][1];
#pragma unroll
                for (int u = 0; u < U; ++u) {
                    LDB(B, N, K, n0, s + u, w[u]);
                    sc[u] = LDS(S, N, K, n0, s + u);
                    const __local ushort *ap = (const __local ushort *)a + (s + u) * GS + lane;
                    ar[u][0] = (ushort8)(ap[0], ap[16], ap[32], ap[48], ap[64], ap[80], ap[96], ap[112]);
                }
#pragma unroll
                for (int u = 0; u < U; ++u) acc = step(acc, w[u], sc[u], ar[u]);
            }
            for (; s < s_end; ++s) {
                uint w[8];
                LDB(B, N, K, n0, s, w);
                const uint sc = LDS(S, N, K, n0, s);
                const __local ushort *ap = (const __local ushort *)a + s * GS + lane;
                ushort8 ar[1];
                ar[0] = (ushort8)(ap[0], ap[16], ap[32], ap[48], ap[64], ap[80], ap[96], ap[112]);
                acc = step(acc, w, sc, ar);
            }
        }
        if (ls > 1) {
            if (sgk > 0) red[((sgk - 1) * nsgn + sgn) * 16 + lane] = acc;
            barrier(CLK_LOCAL_MEM_FENCE);
            if (sgk == 0) {
                for (int j = 0; j < ls - 1; ++j) acc += red[(j * nsgn + sgn) * 16 + lane];
            }
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (sgk == 0 && n0 < N) out[n0 + lane] = acc;
    }
}

#define KMAX 17408

// Flat GEMV: the (column block, k-step) space is cut into equal contiguous ranges, one per
// sub-group, so every sub-group streams without work-group barriers; partial column sums
// are combined with fp32 atomics (out must be zeroed beforehand).
inline void gemv_flat(const __local half *a, const __global uint *B, const __global half *S,
                      __global float *out, int N, int K) {
    const int lane = get_sub_group_local_id();
    const int T = get_num_groups(0) * NSG;
    const int t = get_group_id(0) * NSG + get_sub_group_id();
    const int nsteps = K / GS;
    const long total = (long)(N / 16) * nsteps;
    const int j0 = (int)(total * t / T), j1 = (int)(total * (t + 1) / T);
    int cb = j0 / nsteps, s = j0 - cb * nsteps;
    float acc = 0.0f;
    for (int j = j0; j < j1; j += U) {
        uint w[U][8];
        uint sc[U];
        ushort8 ar[U][1];
        int cbu[U], su[U];
        {
            int c = cb, ss = s;
#pragma unroll
            for (int u = 0; u < U; ++u) {
                cbu[u] = c;
                su[u] = ss;
                if (++ss == nsteps) ss = 0, ++c;
            }
            cb = c;
            s = ss;
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (j + u < j1) {
                LDB(B, N, K, cbu[u] * 16, su[u], w[u]);
                sc[u] = LDS(S, N, K, cbu[u] * 16, su[u]);
                const __local ushort *ap = (const __local ushort *)a + su[u] * GS + lane;
                ar[u][0] = (ushort8)(ap[0], ap[16], ap[32], ap[48], ap[64], ap[80], ap[96], ap[112]);
            }
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
            if (j + u < j1) {
                acc = step(acc, w[u], sc[u], ar[u]);
                if (su[u] == nsteps - 1 || j + u == j1 - 1) {
#ifdef NO_ATOMIC
                    out[cbu[u] * 16 + lane] = acc;
#else
                    atomic_fetch_add_explicit((volatile __global atomic_float *)(out + cbu[u] * 16 + lane), acc,
                                              memory_order_relaxed, memory_scope_device);
#endif
                    acc = 0.0f;
                }
            }
        }
    }
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_flat_seq(volatile __global atomic_uint *ctr, const __global gemv_op_t *ops, int nops, int reps,
                            int sync) {
    __local half a[KMAX];
    uint target = 0;
    const uint nwg = get_num_groups(0);
    for (int r = 0; r < reps; ++r)
        for (int o = 0; o < nops; ++o) {
            const gemv_op_t op = ops[o];
            const __global half *ag = (const __global half *)op.a;
            for (int i = get_local_id(0); i < op.K; i += WG) a[i] = ag[i];
            // zero the output of the op after next (outputs are distinct per op in the bench)
            barrier(CLK_LOCAL_MEM_FENCE);
            gemv_flat(a, (const __global uint *)op.B, (const __global half *)op.S, (__global float *)op.out, op.N,
                      op.K);
            if (sync) grid_sync(ctr, &target, nwg);
            else barrier(CLK_LOCAL_MEM_FENCE);
        }
}

#ifdef TILED
#ifndef PRE
#define PRE 4
#endif
#ifdef SWZ
// time-ordered tile placement: the i-th tile of every sub-group's range is contiguous across sub-groups
#define PHYS(j, j0) ((((j) - (j0)) / SWZ) * (get_num_groups(0) * NSG * SWZ) + \
                     (get_group_id(0) * NSG + get_sub_group_id()) * SWZ + ((j) - (j0)) % SWZ)
#else
#define PHYS(j, j0) (j)
#endif
// Flat tiled GEMV whose first PRE tiles were loaded (before the grid barrier) by the caller.
inline void flat_range(int N, int K, int *j0, int *j1) {
    const int T = get_num_groups(0) * NSG;
    const int t = get_group_id(0) * NSG + get_sub_group_id();
    const long total = (long)(N / 16) * (K / GS);
    *j0 = (int)(total * t / T);
    *j1 = (int)(total * (t + 1) / T);
}

#ifdef ROT
#define ROTV(len) ((int)(((uint)(get_group_id(0) * NSG + get_sub_group_id()) * 2654435761u >> 7) % (uint)(len)))
#else
#define ROTV(len) 0
#endif
#define JMAP(i) (j0 + ((i) + rot >= len ? (i) + rot - len : (i) + rot))

inline void flat_preload(const gemv_op_t op, uint w[PRE][8], uint sc[PRE]) {
    int j0, j1;
    flat_range(op.N, op.K, &j0, &j1);
    const int len = j1 - j0, rot = len > 0 ? ROTV(len) : 0;
    const __global uint *B = (const __global uint *)op.B;
    const __global ushort *S = (const __global ushort *)op.S;
#pragma unroll
    for (int i = 0; i < PRE; ++i)
        if (i < len) {
            const int j = JMAP(i);
            uint8 t_ = intel_sub_group_block_read8(B + (size_t)PHYS(j, j0) * 128);
            w[i][0] = t_.s0; w[i][1] = t_.s1; w[i][2] = t_.s2; w[i][3] = t_.s3;
            w[i][4] = t_.s4; w[i][5] = t_.s5; w[i][6] = t_.s6; w[i][7] = t_.s7;
            sc[i] = intel_sub_group_block_read_us(S + (size_t)PHYS(j, j0) * 16);
        }
}

inline float flat_tile(float acc, const __local half *a, const __private uint *w, uint sc, int j, bool last,
                       int nsteps, __global float *out) {
    const int lane = get_sub_group_local_id();
    const int cb = j / nsteps, s = j - cb * nsteps;
    const __local ushort *ap = (const __local ushort *)a + s * GS + lane;
    ushort8 ar[1];
    ar[0] = (ushort8)(ap[0], ap[16], ap[32], ap[48], ap[64], ap[80], ap[96], ap[112]);
    acc = step(acc, w, sc, ar);
    if (s == nsteps - 1 || last) {
        atomic_fetch_add_explicit((volatile __global atomic_float *)(out + cb * 16 + lane), acc, memory_order_relaxed,
                                  memory_scope_device);
        acc = 0.0f;
    }
    return acc;
}

inline void flat_run(const __local half *a, const gemv_op_t op, uint pw[PRE][8], uint ps[PRE]) {
    int j0, j1;
    flat_range(op.N, op.K, &j0, &j1);
    const int len = j1 - j0, rot = len > 0 ? ROTV(len) : 0;
    const int nsteps = op.K / GS;
    const __global uint *B = (const __global uint *)op.B;
    const __global ushort *S = (const __global ushort *)op.S;
    __global float *out = (__global float *)op.out;
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < PRE; ++i)
        if (i < len) {
            const int j = JMAP(i);
            acc = flat_tile(acc, a, pw[i], ps[i], j, j == j1 - 1 || i == len - 1, nsteps, out);
        }
    for (int i = PRE; i < len; i += U) {
        uint w[U][8];
        uint sc[U];
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (i + u < len) {
                const int j = JMAP(i + u);
                uint8 t_ = intel_sub_group_block_read8(B + (size_t)PHYS(j, j0) * 128);
                w[u][0] = t_.s0; w[u][1] = t_.s1; w[u][2] = t_.s2; w[u][3] = t_.s3;
                w[u][4] = t_.s4; w[u][5] = t_.s5; w[u][6] = t_.s6; w[u][7] = t_.s7;
                sc[u] = intel_sub_group_block_read_us(S + (size_t)PHYS(j, j0) * 16);
            }
#pragma unroll
        for (int u = 0; u < U; ++u)
            if (i + u < len) {
                const int j = JMAP(i + u);
                acc = flat_tile(acc, a, w[u], sc[u], j, j == j1 - 1 || i + u == len - 1, nsteps, out);
            }
    }
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_pre_seq(volatile __global atomic_uint *ctr, const __global gemv_op_t *ops, int nops, int reps,
                           int sync) {
    __local half a[KMAX];
    uint target = 0;
    const uint nwg = get_num_groups(0);
    uint pw[PRE][8], ps[PRE];
    flat_preload(ops[0], pw, ps);
    for (int r = 0; r < reps; ++r)
        for (int o = 0; o < nops; ++o) {
            const gemv_op_t op = ops[o];
            const __global half *ag = (const __global half *)op.a;
            for (int i = get_local_id(0); i < op.K; i += WG) a[i] = ag[i];
            barrier(CLK_LOCAL_MEM_FENCE);
            flat_run(a, op, pw, ps);
            flat_preload(ops[o + 1 < nops ? o + 1 : 0], pw, ps);
            if (sync) grid_sync(ctr, &target, nwg);
            else barrier(CLK_LOCAL_MEM_FENCE);
        }
}
#endif
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void gemv_seq(volatile __global atomic_uint *ctr, const __global gemv_op_t *ops, int nops, int reps,
                       int sync) {
    __local half a[KMAX];
    __local float red[NSG * 16];
    uint target = 0;
    const uint nwg = get_num_groups(0);
    for (int r = 0; r < reps; ++r)
        for (int o = 0; o < nops; ++o) {
            const gemv_op_t op = ops[o];
            const __global half *ag = (const __global half *)op.a;
            for (int i = get_local_id(0); i < op.K; i += WG) a[i] = ag[i];
            barrier(CLK_LOCAL_MEM_FENCE);
            gemv_grid(a, (const __global uint *)op.B, (const __global half *)op.S, (__global float *)op.out, op.N,
                      op.K, op.nsgn, red);
            if (sync) grid_sync(ctr, &target, nwg);
            else barrier(CLK_LOCAL_MEM_FENCE);
        }
}
