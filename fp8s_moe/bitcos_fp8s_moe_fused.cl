// Fused MoE prefill on BITCOS ternary experts x E4M3 scales (the sign-interleaved per-expert buffers and decode of
// ../bitcos_fp8s_moe/bitcos_fp8s_moe.cl, whose decode kernels this file also builds):
//
//   moe_route, moe_gather (moe_route.clh)   rows grouped by expert, pre-gathered activations Xs
//   bitcos_fp8s_moe_gate_up_fused           H[p, n] = silu(Xs[p] . gate_e[:, n]) * (Xs[p] . up_e[:, n]),
//                                           gate and up from one A tile (both BITCOS)
//   bitcos_fp8s_moe_down_combine            O32[tok(p), n] += RW[perm[p]] * (H[p] . down_e[:, n]): fp32 atomics,
//                                           no Y buffer and no combine pass
//   fp8s_moe_finalize (moe_fp8s.clh)        O = DT(O32), O32 = 0
//
//   B* : uint, experts back to back, expert e at word O*[e] (multiple of 16);  S* : E4M3 step pairs per expert
// Per 64-K step and 16-column block the two BITCOS blocks are decoded once (FP8 mask LUT, scale in the FP8 domain,
// native hf8 -> hf) and feed all MT_M / 8 DPAS row blocks. Build with -DSIGN_IL, NUM_EXPERTS, MT_M (multiple of 8),
// MT_N, WG_M, WG_N, 256 GRF.

#define TERNOCL_KERNEL_MOE_ROUTE
#define TERNOCL_KERNEL_MOE_GATHER
#include "bitcos_fp8s_moe.cl"
#include "moe_fp8s.clh"

#ifdef NUM_EXPERTS
// one 16-column block of one expert at the 64-K step k: the four K16 DPAS B operands
inline void bitcos_moe_step_b(__local const uint *lut, const __global uint *B, const __global uchar *S, int N, int K,
        int n0, int k, uint off, uint *rank, int8 *b) {
    const __global uint *signs = B + (size_t)(K / 32) * N + N;
    uint bm[2];
    intel_sub_group_2d_block_read_32b_2r16x1c((__global void *)B, N * 4, K / 32, N * 4, (int2)(n0, k / 32), bm);
    const ushort sw = scale_operand(e4m3_byte_2d(S, N, K, n0, k / GS));
    const uint r0 = *rank, r1 = r0 + popcount(bm[0]);
    *rank = r1 + popcount(bm[1]);
    const uint w0 = r0 >> 5;
    const uint3 q = GATHER_SIGNS(off, w0);
    unpack_block(lut, bm[0], sign_window(q, w0, r0), sw, &b[0], &b[1]);
    unpack_block(lut, bm[1], sign_window(q, w0, r1), sw, &b[2], &b[3]);
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_fp8s_moe_gate_up_fused(const __global int *meta, const __global dt *Xs,
        const __global uint *Bg_all, const __global uint *Og, const __global uchar *Sg_all,
        const __global uint *Bu_all, const __global uint *Ou, const __global uchar *Su_all, __global dt *H_all,
        int N, int K) {
    __local uint lut[256];
    build_lut(lut);  // has a barrier: before the work-group's early exit
    FP8S_MOE_TILE
    const int lane = get_sub_group_local_id();
    const __global uint *Bg = Bg_all + Og[e], *Bu = Bu_all + Ou[e];
    const size_t so = (size_t)e * E4M3_S_BYTES(K, N);
    const __global uchar *Sg = Sg_all + so, *Su = Su_all + so;
    const __global dt *A = Xs + (size_t)row0 * K;
    const size_t bw = (size_t)(K / 32) * N;

    uint offg[NB], offu[NB], rg[NB], ru[NB];
    for (int j = 0; j < NB; ++j) {
        offg[j] = n0 + 16 * j < N ? Bg[bw + n0 + 16 * j + lane] : 0u;
        offu[j] = n0 + 16 * j < N ? Bu[bw + n0 + 16 * j + lane] : 0u;
        rg[j] = ru[j] = 0u;
    }
    float8 ag[MB][NB], au[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) ag[i][j] = au[i][j] = 0.0f;

    for (int k = 0; k < K; k += STEP) {
        ushort a[MB][4][8];
        for (int i = 0; i < MB; ++i)
            for (int c = 0; c < 4; ++c)
                intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A, K * 2, M, K * 2,
                        (int2)(k + 16 * c, m0 + 8 * i), a[i][c]);
        for (int j = 0; j < NB; ++j) {
            if (n0 + 16 * j >= N) continue;
            int8 bg[4], bu[4];
            bitcos_moe_step_b(lut, Bg, Sg, N, K, n0 + 16 * j, k, offg[j], &rg[j], bg);
            bitcos_moe_step_b(lut, Bu, Su, N, K, n0 + 16 * j, k, offu[j], &ru[j], bu);
#pragma unroll
            for (int c = 0; c < 4; ++c)
                for (int i = 0; i < MB; ++i) {
                    const short8 av = as_short8(vload8(0, a[i][c]));
                    ag[i][j] = MAD(av, bg[c], ag[i][j]);
                    au[i][j] = MAD(av, bu[c], au[i][j]);
                }
        }
    }

    __global dt *Hs = H_all + (size_t)row0 * N;
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) {
            float8 v;
            for (int r = 0; r < 8; ++r) {
                const float g = ag[i][j][r] * SCALE_MUL;
                v[r] = g * sigmoid_x(g) * (au[i][j][r] * SCALE_MUL);
            }
            __asm__ volatile("" : "+rw"(v));  // keeps the fp16 cast out of the K loop (spills)
            epi_store8x16(Hs, 0, 0, M, N, m0 + 8 * i, n0 + 16 * j, v);
        }
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_fp8s_moe_down_combine(const __global int *meta, const __global int *perm, const __global dt *RW,
        const __global dt *H_all, const __global uint *B_all, const __global uint *O, const __global uchar *S_all,
        __global float *O32, int N, int K) {
    __local uint lut[256];
    build_lut(lut);
    FP8S_MOE_TILE
    const int lane = get_sub_group_local_id();
    const __global uint *B = B_all + O[e];
    const __global uchar *S = S_all + (size_t)e * E4M3_S_BYTES(K, N);
    const __global dt *A = H_all + (size_t)row0 * K;
    const size_t bw = (size_t)(K / 32) * N;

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
            int8 b[4];
            bitcos_moe_step_b(lut, B, S, N, K, n0 + 16 * j, k, off[j], &rank[j], b);
#pragma unroll
            for (int c = 0; c < 4; ++c)
                for (int i = 0; i < MB; ++i) acc[i][j] = MAD(as_short8(vload8(0, a[i][c])), b[c], acc[i][j]);
        }
    }

    // per row: routing weight and token from perm, then one fp32 atomic per element
    for (int i = 0; i < MB; ++i)
        for (int r = 0; r < 8; ++r) {
            const int row = m0 + 8 * i + r;
            if (row >= M) break;
            const int g = perm[row0 + row];
            const float rw = TOF(RW[g]) * SCALE_MUL;
            __global float *o = O32 + (size_t)(g / TOPK) * N + n0 + lane;
            for (int j = 0; j < NB; ++j)
                if (n0 + 16 * j < N)
                    atomic_fetch_add_explicit((volatile __global atomic_float *)(o + 16 * j), acc[i][j][r] * rw,
                            memory_order_relaxed, memory_scope_device);
        }
}
#endif
