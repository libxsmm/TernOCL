// Fused MoE prefill on int2 experts: the int2_moe_prefill.cl GEMM tile loop with the intermediate traffic
// folded away. Per layer:
//
//   int2_moe_route    (int2_moe_prefill.cl) rows per expert, row-tile offsets (meta), perm, inv
//   int2_moe_gather   (int2_moe_prefill.cl, PREGATHER) Xs[p] = X[perm[p] / TOPK]
//   moe_gate_up       H[p, n] = silu(Xs[p] . Bg_e[:, n]) * (Xs[p] . Bu_e[:, n]): gate and up from one A load
//                     (no U round trip); without PREGATHER the A rows are loaded from X by token in the GEMM
//                     (no Xs, but per-row loads are slower than the gather pass)
//   moe_down_combine  O32[tok(p), n] += RW[perm[p]] * (H[p] . Bd_e[:, n]) by fp32 atomics (no Y, no combine pass)
//   moe_finalize      O = DT(O32), O32 = 0 for the next layer
//
// Build with MT_M (multiple of 16), MT_N, WG_M, WG_N, TOPK, NUM_EXPERTS, 256 GRF.

#define TERNOCL_SELECT_KERNELS
#define TERNOCL_KERNEL_INT2_MOE_ROUTE
#define TERNOCL_KERNEL_INT2_MOE_GATHER
#include "int2_moe_prefill.cl"

#if MT_M % 16
#error "moe_gate_up: MT_M must be a multiple of 16 (row tokens are held 16 per register)"
#endif
// in-GEMM gather: K16 chunks per row load (2, 4 or 8)
#ifndef RK
#define RK 4
#endif

// expert of row tile `tile`: the last one whose first row tile is <= tile
inline int tile_expert(const __global int *meta, int tile) {
    int lo = 0, hi = NUM_EXPERTS - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (meta[NUM_EXPERTS + 1 + mid] <= tile) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

inline float silu(float x) { return x * native_recip(1.0f + native_exp(-x)); }

// PREGATHER: X is the expert-sorted copy Xs (int2_moe_gather) and A goes through 2D block reads
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void moe_gate_up(const __global int *meta, const __global int *perm, const __global dt *X,
        const __global uint *Bg_all, const __global dt *Sg_all, const __global uint *Bu_all,
        const __global dt *Su_all, __global dt *H_all, int N, int K) {
    const int tile = get_group_id(1);
    if (tile >= meta[2 * NUM_EXPERTS + 1]) return;
    const int e = tile_expert(meta, tile);
    const int row0 = meta[e];
    const int M = meta[e + 1] - row0;
    const size_t bo = (size_t)e * (K / 16) * N, so = (size_t)e * (K / GS) * N;
    const __global uint *Bg = Bg_all + bo, *Bu = Bu_all + bo;
    const __global dt *Sg = Sg_all + so, *Su = Su_all + so;
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int m0 = ((tile - meta[NUM_EXPERTS + 1 + e]) * WG_M + sg / WG_N) * MT_M;
    const int n0 = (get_group_id(0) * WG_N + sg % WG_N) * MT_N;

#ifndef PREGATHER
    // token of row m0 + 16 q + lane (rows past the expert read its first row; the store clips them)
    int tok[MT_M / 16];
    for (int q = 0; q < MT_M / 16; ++q) {
        const int r = m0 + 16 * q + lane;
        tok[q] = perm[row0 + (r < M ? r : 0)] / TOPK;
    }
#else
    const __global dt *A = X + (size_t)row0 * K;
#endif

    float8 ag[MB][NB], au[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) ag[i][j] = au[i][j] = 0.0f;

    for (int s = 0; s < K / GS; ++s) {
        uint wg[NB][8], wu[NB][8];
        uint sg2[NB], su2[NB];
        for (int j = 0; j < NB; ++j) {
            intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)Bg, N * 4, K / 16, N * 4,
                    (int2)(n0 + 16 * j, s * 8), wg[j]);
            intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)Bu, N * 4, K / 16, N * 4,
                    (int2)(n0 + 16 * j, s * 8), wu[j]);
            ushort sc;
            intel_sub_group_2d_block_read_16b_1r16x1c((__global void *)Sg, N * 2, K / GS, N * 2,
                    (int2)(n0 + 16 * j, s), &sc);
            sg2[j] = (uint)sc * 0x10001u;
            intel_sub_group_2d_block_read_16b_1r16x1c((__global void *)Su, N * 2, K / GS, N * 2,
                    (int2)(n0 + 16 * j, s), &sc);
            su2[j] = (uint)sc * 0x10001u;
        }
#ifndef PREGATHER
        // row r: one block read of RK x 16 K per row, lane l gets k = 16 h + l (K16 chunk h of the DPAS)
#pragma unroll
        for (int c2 = 0; c2 < GS / (16 * RK); ++c2) {
            ushort a[RK][MT_M];
#pragma unroll
            for (int r = 0; r < MT_M; ++r) {
                const int t = sub_group_broadcast(tok[r / 16], r % 16);
                const __global ushort *p = (const __global ushort *)X + (size_t)t * K + s * GS + 16 * RK * c2;
#if RK == 2
                const ushort2 v = intel_sub_group_block_read_us2(p);
#elif RK == 4
                const ushort4 v = intel_sub_group_block_read_us4(p);
#else
                const ushort8 v = intel_sub_group_block_read_us8(p);
#endif
                for (int h = 0; h < RK; ++h) a[h][r] = v[h];
            }
#define A_OP(h, i) as_short8(vload8(0, &a[h][8 * (i)]))
#define KC RK
#else
#pragma unroll
        for (int c2 = 0; c2 < GS / 32; ++c2) {
            ushort a[MT_M / AR][2 * AR];
            for (int i = 0; i < MT_M / AR; ++i)
                A_READ((__global void *)A, K * 2, M, K * 2, (int2)(s * GS + 32 * c2, m0 + AR * i), a[i]);
#define A_OP(h, i) as_short8(vload8(0, &a[(i) / (AR / 8)][(h) * AR + 8 * ((i) % (AR / 8))]))
#define KC 2
#endif
#pragma unroll
            for (int h = 0; h < KC; ++h)
                for (int j = 0; j < NB; ++j) {
                    const int8 bg = dq_word(wg[j][KC * c2 + h], sg2[j]);
                    const int8 bu = dq_word(wu[j][KC * c2 + h], su2[j]);
                    for (int i = 0; i < MB; ++i) {
                        const short8 av = A_OP(h, i);
                        ag[i][j] = MAD(av, bg, ag[i][j]);
                        au[i][j] = MAD(av, bu, au[i][j]);
                    }
                }
        }
    }

    __global dt *Hs = H_all + (size_t)row0 * N;
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) {
            float8 v;
            for (int r = 0; r < 8; ++r) v[r] = silu(ag[i][j][r]) * au[i][j][r];
            __asm__ volatile("" : "+rw"(v));
            epi_store8x16(Hs, 0, 0, M, N, m0 + 8 * i, n0 + 16 * j, v);
        }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void moe_down_combine(const __global int *meta, const __global int *perm, const __global dt *RW,
        const __global dt *H_all, const __global uint *B_all, const __global dt *S_all, __global float *O32,
        int N, int K) {
    const int tile = get_group_id(1);
    if (tile >= meta[2 * NUM_EXPERTS + 1]) return;
    const int e = tile_expert(meta, tile);
    const int row0 = meta[e];
    const int M = meta[e + 1] - row0;
    const __global dt *A = H_all + (size_t)row0 * K;
    const __global uint *B = B_all + (size_t)e * (K / 16) * N;
    const __global dt *S = S_all + (size_t)e * (K / GS) * N;
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int m0 = ((tile - meta[NUM_EXPERTS + 1 + e]) * WG_M + sg / WG_N) * MT_M;
    const int n0 = (get_group_id(0) * WG_N + sg % WG_N) * MT_N;

    float8 acc[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) acc[i][j] = 0.0f;

    for (int s = 0; s < K / GS; ++s) {
        uint w[NB][8];
        uint s2[NB];
        for (int j = 0; j < NB; ++j) {
            intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)B, N * 4, K / 16, N * 4,
                    (int2)(n0 + 16 * j, s * 8), w[j]);
            ushort sc;
            intel_sub_group_2d_block_read_16b_1r16x1c((__global void *)S, N * 2, K / GS, N * 2,
                    (int2)(n0 + 16 * j, s), &sc);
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

    // rows: routing weight and token from perm (uniform per row), then one fp32 atomic per element
    for (int i = 0; i < MB; ++i)
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + 8 * i + r;
            if (row >= M) break;
            const int g = perm[row0 + row];
            const float rw = TOF(RW[g]);
            __global float *o = O32 + (size_t)(g / TOPK) * N + n0 + lane;
            for (int j = 0; j < NB; ++j)
                if (n0 + 16 * j < N)
                    atomic_fetch_add_explicit((volatile __global atomic_float *)(o + 16 * j), acc[i][j][r] * rw,
                            memory_order_relaxed, memory_scope_device);
        }
}

__kernel void moe_finalize(__global float *O32, __global dt *O) {
    const size_t i = get_global_id(0);
    O[i] = TO_DT(O32[i]);
    O32[i] = 0.0f;
}
