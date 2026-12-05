// Fused MoE prefill on BITCOS experts x E4M3 scales with the weight decode shared by the work-group: per 64-K step
// every (matrix, 16-column block) of the work-group's columns is decoded once (by one owner sub-group, FP8 mask LUT,
// scale in the FP8 domain) into SLM (double-buffered), and all WG_M sub-groups stacked along M read it. One decoded
// B operand then feeds WG_M * MT_M / 8 DPAS instead of MT_M / 8 (bitcos_fp8s_moe_fused.cl).
// A is loaded per K16 chunk (MB 8-row blocks at a time), so tall sub-group tiles (MT_M = 64) fit in 256 GRF.
//
//   bitcos_fp8s_moe_gate_up_wg       H = silu(Xs . gate_e) * (Xs . up_e) over expert row tiles (gate and up decoded
//                                    by the work-group, one A tile)
//   bitcos_fp8s_moe_down_combine_wg  O32[tok] += rw * (H . down_e) (fp32 atomics), finalize as fp8s_moe_finalize
// -DRANK_TAB: each 64-K step's sign rank comes from RT [E][K/64, N] (ushort, non-zeros of the column above the
// step) instead of the running popcount; without it RT is not read.
// Build with -DSIGN_IL, NUM_EXPERTS, MT_M (multiple of 8), MT_N, WG_M, WG_N, 256 GRF.

#define TERNOCL_KERNEL_MOE_ROUTE
#define TERNOCL_KERNEL_MOE_GATHER
#include "bitcos_fp8s_moe.cl"
#include "moe_fp8s.clh"

#ifdef NUM_EXPERTS
#define WG_COLS (WG_N * NB)        // 16-column blocks of the work-group
#define NSG (WG_M * WG_N)          // sub-groups of the work-group
#define UNIT_DW (4 * 8 * 16)       // one decoded 64-K step of one 16-column block: 4 K16 operands x 8 dwords x 16 lanes

// decode one unit (16 columns n.., 64-K step k) into dst
inline void bc_wg_decode(__local const uint *lut, __local uint *dst, const __global uint *B, const __global uchar *S,
        const __global ushort *RT, int N, int K, int n, int k, uint off, uint *rank) {
    const int lane = get_sub_group_local_id();
    const __global uint *signs = B + (size_t)(K / 32) * N + N;
    uint bm[2];
    intel_sub_group_2d_block_read_32b_2r16x1c((__global void *)B, N * 4, K / 32, N * 4, (int2)(n, k / 32), bm);
    const ushort sw = scale_operand(e4m3_byte_2d(S, N, K, n, k / GS));
#ifdef RANK_TAB
    const uint r0 = RT[(size_t)(k / STEP) * N + n + lane];
#else
    const uint r0 = *rank;
    *rank = r0 + popcount(bm[0]) + popcount(bm[1]);
#endif
    const uint r1 = r0 + popcount(bm[0]), w0 = r0 >> 5;
    const uint3 q = GATHER_SIGNS(off, w0);
    int8 b[4];
    unpack_block(lut, bm[0], sign_window(q, w0, r0), sw, &b[0], &b[1]);
    unpack_block(lut, bm[1], sign_window(q, w0, r1), sw, &b[2], &b[3]);
    for (int c = 0; c < 4; ++c)
        for (int i = 0; i < 8; ++i) intel_sub_group_block_write(dst + (c * 8 + i) * 16, (uint)b[c][i]);
}

inline int8 bc_wg_operand(__local const uint *p) {
    int8 b;
    for (int i = 0; i < 8; ++i) b[i] = (int)intel_sub_group_block_read((__local uint *)(p + i * 16));
    return b;
}

#define GU_UNITS (2 * WG_COLS)
#define GU_UPS ((GU_UNITS + NSG - 1) / NSG)

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_fp8s_moe_gate_up_wg(const __global int *meta, const __global dt *Xs,
        const __global uint *Bg_all, const __global uint *Og, const __global uchar *Sg_all, const __global ushort *RTg_all,
        const __global uint *Bu_all, const __global uint *Ou, const __global uchar *Su_all, const __global ushort *RTu_all,
        __global dt *H_all, int N, int K) {
    __local uint lut[256];
    __local uint slm[2 * GU_UNITS * UNIT_DW];  // [buffer][unit = matrix * WG_COLS + column block][operand]
    build_lut(lut);  // has a barrier: before the work-group's early exit
    FP8S_MOE_TILE
    const int lane = get_sub_group_local_id();
    const size_t so = (size_t)e * E4M3_S_BYTES(K, N), ro = (size_t)e * (K / STEP) * N, bw = (size_t)(K / 32) * N;
    const __global uint *Bg = Bg_all + Og[e], *Bu = Bu_all + Ou[e];
    const __global uchar *Sg = Sg_all + so, *Su = Su_all + so;
    const __global ushort *RTg = RTg_all + ro, *RTu = RTu_all + ro;
    const __global dt *A = Xs + (size_t)row0 * K;
    const int nwg = get_group_id(0) * WG_N * MT_N;

    // units owned by this sub-group: u = sg + t * NSG
    uint off[GU_UPS], rank[GU_UPS];
    for (int t = 0; t < GU_UPS; ++t) {
        const int u = sg + t * NSG, n = nwg + 16 * (u % WG_COLS);
        off[t] = u < GU_UNITS && n < N ? ((u / WG_COLS) ? Bu : Bg)[bw + n + lane] : 0u;
        rank[t] = 0u;
    }
    float8 ag[MB][NB], au[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) ag[i][j] = au[i][j] = 0.0f;

    for (int k = 0, it = 0; k < K; k += STEP, ++it) {
        __local uint *buf = slm + (it & 1) * GU_UNITS * UNIT_DW;
        for (int t = 0; t < GU_UPS; ++t) {
            const int u = sg + t * NSG, n = nwg + 16 * (u % WG_COLS);
            if (u < GU_UNITS && n < N) {
                const bool up = u / WG_COLS;
                bc_wg_decode(lut, buf + u * UNIT_DW, up ? Bu : Bg, up ? Su : Sg, up ? RTu : RTg, N, K, n, k, off[t],
                        &rank[t]);
            }
        }
        // the next step decodes into the other buffer; this barrier also orders step it - 1's reads before step it + 1
        barrier(CLK_LOCAL_MEM_FENCE);
        if (m0 < M) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                ushort a[MB][8];
                for (int i = 0; i < MB; ++i)
                    intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A, K * 2, M, K * 2,
                            (int2)(k + 16 * c, m0 + 8 * i), a[i]);
                for (int j = 0; j < NB; ++j) {
                    const int jb = (sg % WG_N) * NB + j;
                    const int8 bg = bc_wg_operand(buf + jb * UNIT_DW + c * 128);
                    const int8 bu = bc_wg_operand(buf + (WG_COLS + jb) * UNIT_DW + c * 128);
                    for (int i = 0; i < MB; ++i) {
                        const short8 av = as_short8(vload8(0, a[i]));
                        ag[i][j] = MAD(av, bg, ag[i][j]);
                        au[i][j] = MAD(av, bu, au[i][j]);
                    }
                }
            }
        }
    }

    if (m0 >= M) return;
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

#define DN_UPS ((WG_COLS + NSG - 1) / NSG)

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_fp8s_moe_down_combine_wg(const __global int *meta, const __global int *perm, const __global dt *RW,
        const __global dt *H_all, const __global uint *B_all, const __global uint *O, const __global uchar *S_all,
        const __global ushort *RT_all, __global float *O32, int N, int K) {
    __local uint lut[256];
    __local uint slm[2 * WG_COLS * UNIT_DW];
    build_lut(lut);
    FP8S_MOE_TILE
    const int lane = get_sub_group_local_id();
    const __global uint *B = B_all + O[e];
    const __global uchar *S = S_all + (size_t)e * E4M3_S_BYTES(K, N);
    const __global ushort *RT = RT_all + (size_t)e * (K / STEP) * N;
    const __global dt *A = H_all + (size_t)row0 * K;
    const size_t bw = (size_t)(K / 32) * N;
    const int nwg = get_group_id(0) * WG_N * MT_N;

    uint off[DN_UPS], rank[DN_UPS];
    for (int t = 0; t < DN_UPS; ++t) {
        const int u = sg + t * NSG, n = nwg + 16 * u;
        off[t] = u < WG_COLS && n < N ? B[bw + n + lane] : 0u;
        rank[t] = 0u;
    }
    float8 acc[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) acc[i][j] = 0.0f;

    for (int k = 0, it = 0; k < K; k += STEP, ++it) {
        __local uint *buf = slm + (it & 1) * WG_COLS * UNIT_DW;
        for (int t = 0; t < DN_UPS; ++t) {
            const int u = sg + t * NSG, n = nwg + 16 * u;
            if (u < WG_COLS && n < N) bc_wg_decode(lut, buf + u * UNIT_DW, B, S, RT, N, K, n, k, off[t], &rank[t]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (m0 < M) {
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                ushort a[MB][8];
                for (int i = 0; i < MB; ++i)
                    intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)A, K * 2, M, K * 2,
                            (int2)(k + 16 * c, m0 + 8 * i), a[i]);
                for (int j = 0; j < NB; ++j) {
                    const int8 b = bc_wg_operand(buf + ((sg % WG_N) * NB + j) * UNIT_DW + c * 128);
                    for (int i = 0; i < MB; ++i) acc[i][j] = MAD(as_short8(vload8(0, a[i])), b, acc[i][j]);
                }
            }
        }
    }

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
