// MoE expert GEMVs on the BITCOS wls GEMV (../bitcos_fp16_upcvt/bitcos_fp16_upcvt.cl, README "BKM: fastest
// GEMV"): one launch covers every (token, expert) pair, the expert index comes from a device buffer, and the
// per-step decode (bitmap 2D read, sign-window gather, SLM table lookups, k16 DPAS) is that file's, unchanged.
//
//   ids  : int [G], G = T * TOPK; row g belongs to token g / TOPK
//   B*   : uint, the BITCOS buffers (bitmap | offsets | sign-interleaved signs | pad) of all experts back to
//          back, expert e at word O*[e] (a multiple of 16: the bitmap 2D reads need a 64 B aligned base)
//   S*   : DT [E, K/128, N]          SR* : uint [E, LS-1, N] slice ranks (unused for LS = 1)
//
//   bitcos_moe_gate_up:  H[g, n] = silu(x_t . gate_e[:, n]) * (x_t . up_e[:, n]),  x_t = X[g / TOPK]
//   bitcos_moe_down:     Y[g, n] = rw[g] * (H[g] . down_e[:, n])                    (fp32)
//   bitcos_moe_reduce:   O[t, n] = sum_j Y[t * TOPK + j, n]
//   bitcos_moe_down_sum: down + reduce in one launch (a work-group walks the TOPK experts of a token)
//
// Build with the wls defines (-DSIGN_IL -DLUT_HB -DU2 -DNPS -DSLM32 -DLB0 -DSGP -DW16, + -DLUT_T on Lunar
// Lake, optional -DA2D: X and H rows are 64 B aligned here) and NSG_N, LS, optional PFD.
// Requires N % 16 == 0 and K % (128 * LS) == 0.

#include "bitcos_fp16_upcvt.cl"

#if !defined(LUT_HB) || !defined(U2) || !defined(SIGN_IL)
#error "bitcos_moe.cl: build with the wls defines (SIGN_IL, LUT_HB, U2, ...)"
#endif
#ifndef TOPK
#define TOPK 8
#endif

// sum over this sub-group's K slice of A[0:K] . B[:, n0 + lane]; n0 < N
#ifdef SWP
// Software-pipelined: the bitmap of step k+2 and the sign gathers of step k+1 are in flight while step k
// decodes, so the bitmap -> popcount -> gather dependency costs no DRAM round trip per step.
#define BM_READ(bm, k) intel_sub_group_2d_block_read_32b_4r16x1c((__global void *)B, N * 4, K / 32, N * 4, (int2)(n0, (k) / 32), bm)
#define S_READ(k) intel_sub_group_block_read_us((const __global ushort *)(S + (size_t)((k) / GS) * N + n0))
inline float bc_dot(__local const lut_t *lut, const __global dt *Arow, const __global uint *B,
        const __global dt *S, const __global uint *SR, int N, int K, int n0, int sgk) {
    const int lane = get_sub_group_local_id();
    const int kslice = K / LS;
    const int k_begin = sgk * kslice, k_end = k_begin + kslice;
    const size_t bw = (size_t)(K / 32) * N;
    const __global uint *signs = B + bw + N;
    const uint off = B[bw + n0 + lane];
    uint bmc[NBLK], bmn[NBLK], rc[NBLK + 1];
    BM_READ(bmc, k_begin);
    uint sc = S_READ(k_begin);
    rc[0] = (LS > 1 && sgk > 0) ? SR[(size_t)(sgk - 1) * N + n0 + lane] : 0u;
#pragma unroll
    for (int b = 0; b < NBLK; ++b) rc[b + 1] = rc[b] + popcount(bmc[b]);
    uint w0c = rc[0] >> 5, w2c = rc[2] >> 5;
    uint3 q0c = GATHER_SIGNS_G(off, w0c), q2c = GATHER_SIGNS_G(off, w2c);
    if (k_begin + KSTEP < k_end) BM_READ(bmn, k_begin + KSTEP);
    float acc = 0.0f;
    for (int k = k_begin; k < k_end; k += KSTEP) {
#ifdef A2D
        ushort ar[2 * NBLK];
        intel_sub_group_2d_block_read_16b_4r16x2c((__global void *)Arow, 64, K / 32, 64, (int2)(0, k / 32), ar);
#define AE(b, h) ar[(h) * NBLK + (b)]
#else
        const ushort8 ar = intel_sub_group_block_read_us8((const __global ushort *)(Arow + k));
#define AE(b, h) ar[2 * (b) + (h)]
#endif
        uint rn[NBLK + 1], bmnn[NBLK], w0n = 0, w2n = 0, scn = 0;
        uint3 q0n = 0, q2n = 0;
        if (k + KSTEP < k_end) {
            rn[0] = rc[NBLK];
#pragma unroll
            for (int b = 0; b < NBLK; ++b) rn[b + 1] = rn[b] + popcount(bmn[b]);
            w0n = rn[0] >> 5;
            w2n = rn[2] >> 5;
            q0n = GATHER_SIGNS_G(off, w0n);
            q2n = GATHER_SIGNS_G(off, w2n);
            scn = S_READ(k + KSTEP);
            if (k + 2 * KSTEP < k_end) BM_READ(bmnn, k + 2 * KSTEP);
        }
        float p = 0.0f;
#pragma unroll
        for (int b = 0; b < NBLK; ++b) {
            int8 b0, b1;
            const uint sw = b < 2 ? sign_window(q0c, w0c, rc[b]) : sign_window(q2c, w2c, rc[b]);
            unpack_block_gemv(lut, bmc[b], sw, &b0, &b1);
            p = MAD(as_short(AE(b, 0)), b0, p);
            p = MAD(as_short(AE(b, 1)), b1, p);
        }
#undef AE
        acc = p * (TOF((ushort)sc) * CODE_SCALE) + acc;
#pragma unroll
        for (int b = 0; b < NBLK; ++b) {
            bmc[b] = bmn[b];
            bmn[b] = bmnn[b];
        }
#pragma unroll
        for (int b = 0; b <= NBLK; ++b) rc[b] = rn[b];
        w0c = w0n;
        w2c = w2n;
        q0c = q0n;
        q2c = q2n;
        sc = scn;
    }
    return acc;
}
#undef BM_READ
#undef S_READ
#else
inline float bc_dot(__local const lut_t *lut, const __global dt *Arow, const __global uint *B,
        const __global dt *S, const __global uint *SR, int N, int K, int n0, int sgk) {
    const int lane = get_sub_group_local_id();
    const int kslice = K / LS;
    const int k_begin = sgk * kslice, k_end = k_begin + kslice;
    const size_t bw = (size_t)(K / 32) * N;
    const __global uint *signs = B + bw + N;
    const uint off = B[bw + n0 + lane];
    uint rank = (LS > 1 && sgk > 0) ? SR[(size_t)(sgk - 1) * N + n0 + lane] : 0u;
    float acc = 0.0f;
    for (int k = k_begin; k < k_end; k += KSTEP) {
        uint bm[NBLK];
        intel_sub_group_2d_block_read_32b_4r16x1c((__global void *)B, N * 4, K / 32, N * 4, (int2)(n0, k / 32), bm);
        const uint sc = intel_sub_group_block_read_us((const __global ushort *)(S + (size_t)(k / GS) * N + n0));
#ifdef A2D
        ushort ar[2 * NBLK];
        intel_sub_group_2d_block_read_16b_4r16x2c((__global void *)Arow, 64, K / 32, 64, (int2)(0, k / 32), ar);
#define AE(b, h) ar[(h) * NBLK + (b)]
#else
        const ushort8 ar = intel_sub_group_block_read_us8((const __global ushort *)(Arow + k));
#define AE(b, h) ar[2 * (b) + (h)]
#endif
        uint r[NBLK + 1];
        r[0] = rank;
#pragma unroll
        for (int b = 0; b < NBLK; ++b) r[b + 1] = r[b] + popcount(bm[b]);
        rank = r[NBLK];
        const uint w0 = r[0] >> 5, w2 = r[2] >> 5;
        const uint3 q0 = GATHER_SIGNS_G(off, w0);
        const uint3 q2 = GATHER_SIGNS_G(off, w2);
#ifdef PFD
        if (k + PFD * KSTEP < k_end)
            intel_sub_group_2d_block_prefetch_32b_4r16x1c((__global void *)B, N * 4, K / 32, N * 4,
                    (int2)(n0, (k + PFD * KSTEP) / 32));
#endif
        float p = 0.0f;
#pragma unroll
        for (int b = 0; b < NBLK; ++b) {
            int8 b0, b1;
            const uint sw = b < 2 ? sign_window(q0, w0, r[b]) : sign_window(q2, w2, r[b]);
            unpack_block_gemv(lut, bm[b], sw, &b0, &b1);
            p = MAD(as_short(AE(b, 0)), b0, p);
            p = MAD(as_short(AE(b, 1)), b1, p);
        }
#undef AE
        acc = p * (TOF((ushort)sc) * CODE_SCALE) + acc;
    }
    return acc;
}
#endif

#ifdef GU2
// gate and up in one k loop: two independent load -> rank -> gather -> lookup chains per step, one A read
#ifdef SGP
#define GSJ(s, o, w) gather_signs_p(s, o, w)
#else
#define GSJ(s, o, w) ((uint3)((s)[(o) + 16 * (w)], (s)[(o) + 16 * (w) + 16], (s)[(o) + 16 * (w) + 32]))
#endif
inline float2 bc_dot2(__local const lut_t *lut, const __global dt *Arow,
        const __global uint *B0, const __global dt *S0, const __global uint *SR0,
        const __global uint *B1, const __global dt *S1, const __global uint *SR1, int N, int K, int n0, int sgk) {
    const int lane = get_sub_group_local_id();
    const int kslice = K / LS;
    const int k_begin = sgk * kslice, k_end = k_begin + kslice;
    const size_t bw = (size_t)(K / 32) * N;
    const __global uint *Bj[2] = {B0, B1};
    const __global dt *Sj[2] = {S0, S1};
    const __global uint *sg[2] = {B0 + bw + N, B1 + bw + N};
    uint off[2], rank[2];
    off[0] = B0[bw + n0 + lane];
    off[1] = B1[bw + n0 + lane];
    rank[0] = (LS > 1 && sgk > 0) ? SR0[(size_t)(sgk - 1) * N + n0 + lane] : 0u;
    rank[1] = (LS > 1 && sgk > 0) ? SR1[(size_t)(sgk - 1) * N + n0 + lane] : 0u;
    float acc[2] = {0.0f, 0.0f};
    for (int k = k_begin; k < k_end; k += KSTEP) {
        uint bm[2][NBLK], sc[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            intel_sub_group_2d_block_read_32b_4r16x1c((__global void *)Bj[j], N * 4, K / 32, N * 4, (int2)(n0, k / 32), bm[j]);
            sc[j] = intel_sub_group_block_read_us((const __global ushort *)(Sj[j] + (size_t)(k / GS) * N + n0));
        }
#ifdef A2D
        ushort ar[2 * NBLK];
        intel_sub_group_2d_block_read_16b_4r16x2c((__global void *)Arow, 64, K / 32, 64, (int2)(0, k / 32), ar);
#define AE(b, h) ar[(h) * NBLK + (b)]
#else
        const ushort8 ar = intel_sub_group_block_read_us8((const __global ushort *)(Arow + k));
#define AE(b, h) ar[2 * (b) + (h)]
#endif
        uint r[2][NBLK + 1], w0[2], w2[2];
        uint3 q0[2], q2[2];
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            r[j][0] = rank[j];
#pragma unroll
            for (int b = 0; b < NBLK; ++b) r[j][b + 1] = r[j][b] + popcount(bm[j][b]);
            rank[j] = r[j][NBLK];
            w0[j] = r[j][0] >> 5;
            w2[j] = r[j][2] >> 5;
            q0[j] = GSJ(sg[j], off[j], w0[j]);
            q2[j] = GSJ(sg[j], off[j], w2[j]);
        }
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            float p = 0.0f;
#pragma unroll
            for (int b = 0; b < NBLK; ++b) {
                int8 b0, b1;
                const uint sw = b < 2 ? sign_window(q0[j], w0[j], r[j][b]) : sign_window(q2[j], w2[j], r[j][b]);
                unpack_block_gemv(lut, bm[j][b], sw, &b0, &b1);
                p = MAD(as_short(AE(b, 0)), b0, p);
                p = MAD(as_short(AE(b, 1)), b1, p);
            }
            acc[j] = p * (TOF((ushort)sc[j]) * CODE_SCALE) + acc[j];
        }
#undef AE
    }
    return (float2)(acc[0], acc[1]);
}
#endif

inline bool bc_reduce_ls(__local float *red, float *acc, int sgk, int sgn, int lane) {
#if LS > 1
    if (sgk > 0) red[((sgk - 1) * NSG_N + sgn) * 16 + lane] = *acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgk > 0) return false;
    for (int j = 0; j < LS - 1; ++j) *acc += red[(j * NSG_N + sgn) * 16 + lane];
#endif
    return true;
}

#ifdef LB0
#define LUT_KEEP(l) __asm__ volatile("" :: "rw"((uint)(size_t)(l)))
#else
#define LUT_KEEP(l)
#endif
#define BC_PROLOGUE                                         \
    __local lut_t lut[LUT_ENTRIES * REP];                   \
    build_lut_gemv(lut);                                    \
    LUT_KEEP(lut);                                          \
    const int lane = get_sub_group_local_id();              \
    const int sg = get_sub_group_id();                      \
    const int sgn = sg % NSG_N;                             \
    const int sgk = sg / NSG_N;                             \
    const int n0 = (get_group_id(0) * NSG_N + sgn) * 16;    \
    const int nsteps = K / GS;

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_BITCOS_MOE_GATE_UP)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void bitcos_moe_gate_up(const __global int *ids, const __global dt *X,
        const __global uint *Bg, const __global uint *Og, const __global dt *Sg, const __global uint *SRg,
        const __global uint *Bu, const __global uint *Ou, const __global dt *Su, const __global uint *SRu,
        __global dt *H, int N, int K) {
    BC_PROLOGUE
    const int g = get_group_id(1);
    const int e = ids[g];
    float ag = 0.0f, au = 0.0f;
    if (n0 < N) {
        const __global dt *x = X + (size_t)(g / TOPK) * K;
        const size_t so = (size_t)e * nsteps * N, ro = (size_t)e * (LS - 1) * N;
#ifdef GU2
        const float2 gu = bc_dot2(lut, x, Bg + Og[e], Sg + so, SRg + ro, Bu + Ou[e], Su + so, SRu + ro, N, K, n0, sgk);
        ag = gu.x;
        au = gu.y;
#else
        ag = bc_dot(lut, x, Bg + Og[e], Sg + so, SRg + ro, N, K, n0, sgk);
        au = bc_dot(lut, x, Bu + Ou[e], Su + so, SRu + ro, N, K, n0, sgk);
#endif
    }
#if LS > 1
    __local float red_g[(LS - 1) * NSG_N * 16];
    __local float red_u[(LS - 1) * NSG_N * 16];
    bc_reduce_ls(red_g, &ag, sgk, sgn, lane);
    if (!bc_reduce_ls(red_u, &au, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    H[(size_t)g * N + n0 + lane] = TO_DT(ag * sigmoid_x(ag) * au);
}
#endif

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_BITCOS_MOE_DOWN)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void bitcos_moe_down(const __global int *ids, const __global dt *H, const __global dt *RW,
        const __global uint *B, const __global uint *O, const __global dt *S, const __global uint *SR,
        __global float *Y, int N, int K) {
    BC_PROLOGUE
    const int g = get_group_id(1);
    const int e = ids[g];
    float acc = 0.0f;
    if (n0 < N)
        acc = bc_dot(lut, H + (size_t)g * K, B + O[e], S + (size_t)e * nsteps * N, SR + (size_t)e * (LS - 1) * N,
                N, K, n0, sgk);
#if LS > 1
    __local float red[(LS - 1) * NSG_N * 16];
    if (!bc_reduce_ls(red, &acc, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    Y[(size_t)g * N + n0 + lane] = acc * TOF(RW[g]);
}
#endif

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_BITCOS_MOE_REDUCE)
__kernel void bitcos_moe_reduce(const __global float *Y, __global dt *O, int N) {
    const int n = get_global_id(0);
    const int t = get_global_id(1);
    if (n >= N) return;
    float s = 0.0f;
    for (int j = 0; j < TOPK; ++j) s += Y[((size_t)t * TOPK + j) * N + n];
    O[(size_t)t * N + n] = TO_DT(s);
}
#endif

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_BITCOS_MOE_DOWN_SUM)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void bitcos_moe_down_sum(const __global int *ids, const __global dt *H, const __global dt *RW,
        const __global uint *B, const __global uint *O, const __global dt *S, const __global uint *SR,
        __global dt *Out, int N, int K) {
    BC_PROLOGUE
    const int t = get_group_id(1);
    float acc = 0.0f;
    if (n0 < N)
        for (int j = 0; j < TOPK; ++j) {
            const int g = t * TOPK + j;
            const int e = ids[g];
            acc += TOF(RW[g]) * bc_dot(lut, H + (size_t)g * K, B + O[e], S + (size_t)e * nsteps * N,
                    SR + (size_t)e * (LS - 1) * N, N, K, n0, sgk);
        }
#if LS > 1
    __local float red[(LS - 1) * NSG_N * 16];
    if (!bc_reduce_ls(red, &acc, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    Out[(size_t)t * N + n0 + lane] = TO_DT(acc);
}
#endif
