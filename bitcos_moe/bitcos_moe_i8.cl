// BITCOS MoE on the s8 x s2 DPAS: the BITCOS weights (same sign-interleaved per-expert buffers as
// bitcos_moe.cl) are decoded straight into int2 codes, which the int2 x int8 DPAS takes natively, and the
// activations are int8 per (row, 128-group) as int2_int8_dpas.cl. A byte table maps (presence nibble, next
// four compact sign bits) to the four 2-bit codes (presence in the low bit, sign in the high bit), so a
// 32-row block is 8 byte lookups and shifts into the two B words of one k32 DPAS: no fp16 widening and
// half the DPAS of the fp16 path.
//
// Decode (one launch per projection pair, as bitcos_moe.cl; activations quantized inside the GEMV):
//   bitcos_moe_i8_gate_up, bitcos_moe_i8_down, bitcos_moe_i8_reduce, bitcos_moe_i8_down_sum
// Prefill (route / gather / quant / combine of int2_moe_prefill_int8.cl):
//   bitcos_moe_gemm_mt_i8   per-expert M-tiled GEMM; each 16-column block is decoded once per 128-K step
//                           and reused for all MT_M/8 row blocks
//
// Build with -DSIGN_IL, NSG_N / LS (decode, K % (128 * LS) == 0) or MT_M / MT_N / WG_M / WG_N / QMODE (prefill).

#include "int2_moe_prefill_int8.cl"

#ifndef SIGN_IL
#error "bitcos_moe_i8.cl: the expert buffers are sign-interleaved, build with -DSIGN_IL"
#endif
#ifdef LUT_T
#define LUT8_IDX(m, s) (((s) << 4) | (m))
#else
#define LUT8_IDX(m, s) (((m) << 4) | (s))
#endif

inline void build_lut8(__local uchar *lut) {
    for (int idx = get_local_id(0); idx < 256; idx += get_local_size(0)) {
        const uint m = (uint)idx >> 4, s = (uint)idx & 15u;
        uint v = 0, r = 0;
        for (int i = 0; i < 4; ++i) {
            const uint p = (m >> i) & 1u;
            v |= (p ? (((s >> r) & 1u) ? 3u : 1u) : 0u) << (2 * i);
            r += p;
        }
        lut[LUT8_IDX(m, s)] = (uchar)v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// sign window at bit `rank` from the words q gathered at word w0 (rank / 32 - w0 is 0 or 1)
inline uint sign_win(uint3 q, uint w0, uint rank) {
    const uint m = (rank >> 5) - w0;
    const uint lo = m ? q.y : q.x, hi = m ? q.z : q.y;
    const uint sh = rank & 31u;
    return (lo >> sh) | ((hi << ((32u - sh) & 31u)) & (sh ? 0xffffffffu : 0u));
}

// one base pointer, the other two words at immediate offsets (SIGN_IL: word w of a column at o + 16 w)
inline uint3 gather3(const __global uint *signs, uint o, uint w) {
    const __global uint *p = signs + (o + 16u * w);
    return (uint3)(p[0], p[16], p[32]);
}

// 32-row block: bitmap word bmp, sign window w -> the two B words (rows 0-15, 16-31) of the k32 operand
inline uint2 decode_block8(__local const uchar *lut, uint bmp, uint w) {
    uint d[2] = {0u, 0u};
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const uint m = (bmp >> (4 * g)) & 15u;
        d[g / 4] |= (uint)lut[LUT8_IDX(m, w & 15u)] << (8 * (g % 4));
        w >>= popcount(m);
    }
    return (uint2)(d[0], d[1]);
}

// 128-K step k of column block n0: bitmap, rank advance, two 3-word sign gathers, 4 blocks -> w[8]
inline void decode_step8(__local const uchar *lut, const __global uint *B, const __global uint *signs,
        uint off, uint *rank, int N, int K, int n0, int k, uint *w) {
    uint bm[4];
    intel_sub_group_2d_block_read_32b_4r16x1c((__global void *)B, N * 4, K / 32, N * 4, (int2)(n0, k / 32), bm);
    uint r[5];
    r[0] = *rank;
#pragma unroll
    for (int b = 0; b < 4; ++b) r[b + 1] = r[b] + popcount(bm[b]);
    *rank = r[4];
    const uint w0 = r[0] >> 5, w2 = r[2] >> 5;
    const uint3 q0 = gather3(signs, off, w0), q2 = gather3(signs, off, w2);
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint2 c = decode_block8(lut, bm[b], b < 2 ? sign_win(q0, w0, r[b]) : sign_win(q2, w2, r[b]));
        w[2 * b] = c.x;
        w[2 * b + 1] = c.y;
    }
}

// ---------------------------------------------------------------------------
// Decode GEMVs

// A[s*128 .. s*128+128) as int8 pairs (aq[c] = K 32c + 2 lane, +1), returns 1 / SA (SA = DT(127 / absmax))
inline float quant_step8(const __global dt *A, int s, short *aq) {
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

inline float dot_step8(const uint *w, const short *aq, float sb_inv) {
    int ia = 0;
#pragma unroll
    for (int c = 0; c < 4; ++c) ia = intel_sub_group_i8_i2_matrix_mad_k32(aq[c], (int2)(w[2 * c], w[2 * c + 1]), ia);
    return convert_float(ia) * sb_inv;
}

// NP projections (1 or 2) on the same activation row, this sub-group's K slice
#define BC8_DOT(NP)                                                                                          \
    inline void bc8_dot##NP(__local const uchar *lut, const __global dt *A, const __global uint *const *Bp,      \
            const __global dt *const *Sp, const __global uint *const *SRp, int N, int K, int n0, int sgk,        \
            float *acc) {                                                                                       \
        const int lane = get_sub_group_local_id();                                                              \
        const int kslice = K / LS, k_begin = sgk * kslice, k_end = k_begin + kslice;                           \
        const size_t bw = (size_t)(K / 32) * N;                                                                  \
        uint off[NP], rank[NP];                                                                                  \
        for (int j = 0; j < NP; ++j) {                                                                           \
            off[j] = Bp[j][bw + n0 + lane];                                                                     \
            rank[j] = (LS > 1 && sgk > 0) ? SRp[j][(size_t)(sgk - 1) * N + n0 + lane] : 0u;                     \
            acc[j] = 0.0f;                                                                                       \
        }                                                                                                        \
        for (int k = k_begin; k < k_end; k += GS) {                                                              \
            short aq[4];                                                                                         \
            const float inv = quant_step8(A, k / GS, aq);                                                        \
            for (int j = 0; j < NP; ++j) {                                                                       \
                uint w[8];                                                                                       \
                decode_step8(lut, Bp[j], Bp[j] + bw + N, off[j], &rank[j], N, K, n0, k, w);                      \
                const float sb = TOF(intel_sub_group_block_read_us(                                              \
                        (const __global ushort *)(Sp[j] + (size_t)(k / GS) * N + n0)));                          \
                acc[j] += dot_step8(w, aq, sb * inv);                                                            \
            }                                                                                                    \
        }                                                                                                        \
    }
BC8_DOT(1)
BC8_DOT(2)

inline bool bc8_reduce_ls(__local float *red, float *acc, int sgk, int sgn, int lane) {
#if LS > 1
    if (sgk > 0) red[((sgk - 1) * NSG_N + sgn) * 16 + lane] = *acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgk > 0) return false;
    for (int j = 0; j < LS - 1; ++j) *acc += red[(j * NSG_N + sgn) * 16 + lane];
#endif
    return true;
}

#define BC8_PROLOGUE                                        \
    __local uchar lut[256];                                 \
    build_lut8(lut);                                        \
    const int lane = get_sub_group_local_id();              \
    const int sg = get_sub_group_id();                      \
    const int sgn = sg % NSG_N;                             \
    const int sgk = sg / NSG_N;                             \
    const int n0 = (get_group_id(0) * NSG_N + sgn) * 16;    \
    const int nsteps = K / GS;

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_BITCOS_MOE_I8_GATE_UP)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void bitcos_moe_i8_gate_up(const __global int *ids, const __global dt *X,
        const __global uint *Bg, const __global uint *Og, const __global dt *Sg, const __global uint *SRg,
        const __global uint *Bu, const __global uint *Ou, const __global dt *Su, const __global uint *SRu,
        __global dt *H, int N, int K) {
    BC8_PROLOGUE
    const int g = get_group_id(1);
    const int e = ids[g];
    float acc[2] = {0.0f, 0.0f};
    if (n0 < N) {
        const size_t so = (size_t)e * nsteps * N, ro = (size_t)e * (LS - 1) * N;
        const __global uint *Bp[2] = {Bg + Og[e], Bu + Ou[e]};
        const __global dt *Sp[2] = {Sg + so, Su + so};
        const __global uint *SRp[2] = {SRg + ro, SRu + ro};
        bc8_dot2(lut, X + (size_t)(g / TOPK) * K, Bp, Sp, SRp, N, K, n0, sgk, acc);
    }
#if LS > 1
    __local float red_g[(LS - 1) * NSG_N * 16];
    __local float red_u[(LS - 1) * NSG_N * 16];
    bc8_reduce_ls(red_g, &acc[0], sgk, sgn, lane);
    if (!bc8_reduce_ls(red_u, &acc[1], sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    H[(size_t)g * N + n0 + lane] = TO_DT(acc[0] * sigmoid_x(acc[0]) * acc[1]);
}
#endif

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_BITCOS_MOE_I8_DOWN)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void bitcos_moe_i8_down(const __global int *ids, const __global dt *H, const __global dt *RW,
        const __global uint *B, const __global uint *O, const __global dt *S, const __global uint *SR,
        __global float *Y, int N, int K) {
    BC8_PROLOGUE
    const int g = get_group_id(1);
    const int e = ids[g];
    float acc = 0.0f;
    if (n0 < N) {
        const __global uint *Bp[1] = {B + O[e]};
        const __global dt *Sp[1] = {S + (size_t)e * nsteps * N};
        const __global uint *SRp[1] = {SR + (size_t)e * (LS - 1) * N};
        bc8_dot1(lut, H + (size_t)g * K, Bp, Sp, SRp, N, K, n0, sgk, &acc);
    }
#if LS > 1
    __local float red[(LS - 1) * NSG_N * 16];
    if (!bc8_reduce_ls(red, &acc, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    Y[(size_t)g * N + n0 + lane] = acc * TOF(RW[g]);
}
#endif

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_BITCOS_MOE_I8_REDUCE)
__kernel void bitcos_moe_i8_reduce(const __global float *Y, __global dt *O, int N) {
    const int n = get_global_id(0);
    const int t = get_global_id(1);
    if (n >= N) return;
    float s = 0.0f;
    for (int j = 0; j < TOPK; ++j) s += Y[((size_t)t * TOPK + j) * N + n];
    O[(size_t)t * N + n] = TO_DT(s);
}
#endif

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_BITCOS_MOE_I8_DOWN_SUM)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void bitcos_moe_i8_down_sum(const __global int *ids, const __global dt *H, const __global dt *RW,
        const __global uint *B, const __global uint *O, const __global dt *S, const __global uint *SR,
        __global dt *Out, int N, int K) {
    BC8_PROLOGUE
    const int t = get_group_id(1);
    float acc = 0.0f;
    if (n0 < N)
        for (int j = 0; j < TOPK; ++j) {
            const int g = t * TOPK + j;
            const int e = ids[g];
            const __global uint *Bp[1] = {B + O[e]};
            const __global dt *Sp[1] = {S + (size_t)e * nsteps * N};
            const __global uint *SRp[1] = {SR + (size_t)e * (LS - 1) * N};
            float a;
            bc8_dot1(lut, H + (size_t)g * K, Bp, Sp, SRp, N, K, n0, sgk, &a);
            acc += TOF(RW[g]) * a;
        }
#if LS > 1
    __local float red[(LS - 1) * NSG_N * 16];
    if (!bc8_reduce_ls(red, &acc, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    Out[(size_t)t * N + n0 + lane] = TO_DT(acc);
}
#endif

// ---------------------------------------------------------------------------
// Prefill: int2_moe_gemm_mt_i8 with the B words of each 16-column block decoded from BITCOS
#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_BITCOS_MOE_GEMM_MT_I8)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_moe_gemm_mt_i8(const __global int *meta, const __global dt *A_all,
        const __global char *Aq_all, const __global dt *SA, const __global uint *B_all, const __global uint *O,
        const __global dt *SB_all, __global ct *C_all, const __global dt *Other_all, int G, int N, int K) {
    __local uchar lut[256];
    build_lut8(lut);  // has a barrier: before the work-group's early exit
    if ((int)get_group_id(1) >= meta[2 * NUM_EXPERTS + 1]) return;
    SFC_AT(meta[2 * NUM_EXPERTS + 1]);
    const int tile = SFC_GY;
    int lo = 0, hi = NUM_EXPERTS - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (meta[NUM_EXPERTS + 1 + mid] <= tile) lo = mid;
        else hi = mid - 1;
    }
    const int e = lo;
    const int row0 = meta[e];
    const int M = meta[e + 1] - row0;
    const __global dt *A = A_all + (size_t)row0 * K;
    const __global char *Aq = Aq_all + (size_t)row0 * K;
    const __global uint *B = B_all + O[e];
    const __global dt *SB = SB_all + (size_t)e * (K / GS) * N;
    __global ct *C = C_all + (size_t)row0 * N;
    const __global dt *Other = Other_all + (size_t)row0 * N;
    const __global ct *Bias = 0;

    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int m0 = ((tile - meta[NUM_EXPERTS + 1 + e]) * WG_M + sg / WG_N) * MT_M;
    const int n0 = (SFC_GX * WG_N + sg % WG_N) * MT_N;
    const size_t bw = (size_t)(K / 32) * N;
    const __global uint *signs = B + bw + N;
#ifdef SLMB
    // the work-group's WG_N * NB column blocks are decoded once per 128-K step, one per sub-group, into a
    // double-buffered SLM tile that all WG_M row groups read (one barrier per step)
#if WG_M < NB
#error "SLMB: one decoded block per sub-group needs WG_M >= MT_N / 16"
#endif
    __local uint wsl[2][WG_N * NB][8 * 16];
    const int own = sg, nown = SFC_GX * WG_N * MT_N + 16 * own;
    const bool owner = own < WG_N * NB;
    uint offo = owner && nown < N ? B[bw + nown + lane] : 0u, ranko = 0u;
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
        if (owner) {
            uint wo[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
            if (nown < N) decode_step8(lut, B, signs, offo, &ranko, N, K, nown, s * GS, wo);
            for (int c = 0; c < 8; ++c) wsl[s & 1][own][c * 16 + lane] = wo[c];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = 0; j < NB; ++j) {
            for (int c = 0; c < 8; ++c) w[j][c] = wsl[s & 1][(sg % WG_N) * NB + j][c * 16 + lane];
            sb[j] = n0 + 16 * j < N
                    ? TOF(intel_sub_group_block_read_us((const __global ushort *)(SB + (size_t)s * N + n0 + 16 * j)))
                    : 0.0f;
        }
#else
        for (int j = 0; j < NB; ++j) {
            if (n0 + 16 * j < N) {
                decode_step8(lut, B, signs, off[j], &rank[j], N, K, n0 + 16 * j, s * GS, w[j]);
                sb[j] = TOF(intel_sub_group_block_read_us((const __global ushort *)(SB + (size_t)s * N + n0 + 16 * j)));
            } else {
                for (int c = 0; c < 8; ++c) w[j][c] = 0u;
                sb[j] = 0.0f;
            }
        }
#endif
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
#else
            uint a[4][8];
            for (int c = 0; c < 4; ++c)
                intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)A, K * 2, M,
                        K * 2, (int2)(s * GS / 2 + 16 * c, mr), a[c]);
#endif
            const float sal = TOF(SA[(size_t)s * LDSA(G) + min(row0 + mr + (int)get_sub_group_local_id(), G - 1)]);
#if QMODE != 0
            for (int c = 0; c < 4; ++c) aq[c] = quant8x32(vload8(0, a[c]), sal);
#endif
            const float invl = native_recip(sal);
            for (int r = 0; r < 8; ++r) inv[r] = sub_group_broadcast(invl, r);
            for (int j = 0; j < NB; ++j) {
                int8 ia = 0;
                for (int c = 0; c < 4; ++c)
                    ia = intel_sub_group_i8_i2_matrix_mad_k32(aq[c], (int2)(w[j][2 * c], w[j][2 * c + 1]), ia);
                const float8 fi = convert_float8(ia);
                for (int r = 0; r < 8; ++r) acc[i][j][r] += fi[r] * (sb[j] * inv[r]);
            }
        }
    }

    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j)
            epi_store8x16(C, Other, Bias, M, N, m0 + 8 * i, n0 + 16 * j, acc[i][j]);
}
#endif
