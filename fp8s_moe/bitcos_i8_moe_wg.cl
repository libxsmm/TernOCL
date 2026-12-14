// Xe3P: -DINT2_VIA_SHFL decodes directly to s8 in registers; add -DBITCOS_USE_SLM for the shared path.
// Fused MoE prefill on BITCOS experts x E4M3 scales on the native s8 x s2 DPAS: per 128-K step every (matrix,
// 16-column block) of the work-group's columns is decoded once from BITCOS straight to int2 codes (byte LUT,
// ../common/bitcos_decode8.clh, no fp16 operand build) into SLM (double-buffered) and shared by all WG_M sub-groups.
// Activations are int8 per (row, 128-group), quantized upfront (quant_a + int2_moe_gather_q of
// int2_moe_prefill_int8.cl); E4M3 weight scales and the activation scales are applied per 128-group in fp32.
//
//   int2_moe_route, quant_a, int2_moe_gather_q   (int2_moe_prefill_int8.cl)
//   bitcos_i8_moe_gate_up_wg       H = silu(Xs . gate_e) * (Xs . up_e) over expert row tiles, fp16 out
//   quant_a on H                   int8 H and its scales
//   bitcos_i8_moe_down_combine_wg  O32[tok] += rw * (H . down_e) (fp32 atomics), then bitcos_i8_moe_finalize
// Build with -DSIGN_IL -DFP8S -DQMODE=0 -DWRITE_Q, NUM_EXPERTS, MT_M (multiple of 8), MT_N, WG_M, WG_N, 256 GRF.

#include "int2_moe_prefill_int8.cl"
#include "bitcos_decode8.clh"

#if defined(INT2_VIA_SHFL) && !defined(BITCOS_USE_SLM)
#define BC8_REGISTER
#endif

#ifndef SIGN_IL
#error "bitcos_i8_moe_wg.cl: the expert buffers are sign-interleaved, build with -DSIGN_IL"
#endif
#ifndef SCALE_MUL
#define SCALE_MUL 1.0f
#endif

#define WG_COLS (WG_N * NB)
#define NSG (WG_M * WG_N)
#define UNIT_DW (8 * 16)  // one decoded 128-K step of one 16-column block: 8 int2 words x 16 lanes

__kernel void bitcos_i8_moe_finalize(__global float *O32, __global dt *O) {
    const size_t i = get_global_id(0);
    O[i] = TO_DT(O32[i]);
    O32[i] = 0.0f;
}

inline int bc8_expert(const __global int *meta, int tile) {
    int lo = 0, hi = NUM_EXPERTS - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) / 2;
        if (meta[NUM_EXPERTS + 1 + mid] <= tile) lo = mid;
        else hi = mid - 1;
    }
    return lo;
}

#define BC8_TILE                                                                       \
    const int tile = get_group_id(1);                                                  \
    if (tile >= meta[2 * NUM_EXPERTS + 1]) return;                                     \
    const int e = bc8_expert(meta, tile);                                              \
    const int row0 = meta[e];                                                          \
    const int M = meta[e + 1] - row0;                                                  \
    const int sg = get_sub_group_id();                                                 \
    const int lane = get_sub_group_local_id();                                         \
    const int m0 = ((tile - meta[NUM_EXPERTS + 1 + e]) * WG_M + sg / WG_N) * MT_M;     \
    const int n0 = (get_group_id(0) * WG_N + sg % WG_N) * MT_N;                        \
    const int nwg = get_group_id(0) * WG_N * MT_N;

// decode one unit (16 columns n.., 128-K step k) into dst
inline void bc8_decode(__local const uchar *lut, __local uint *dst, const __global uint *B, int N, int K, int n, int k,
        uint off, uint *rank) {
    uint w[8];
    decode_step8(lut, B, B + (size_t)(K / 32) * N + N, off, rank, N, K, n, k, w);
    for (int c = 0; c < 8; ++c) intel_sub_group_block_write(dst + c * 16, w[c]);
}

// int8 rows of row block i at step s: the four k32 A operands, and 1 / activation scale of the 8 rows
inline void bc8_a(const __global char *Aq, const __global dt *SA, int G, int row0, int M, int K, int mr, int s,
        short8 *aq, float *inv) {
    ushort t[2][16];
    for (int h = 0; h < 2; ++h)
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void *)Aq, K, M, K, (int2)(s * GS / 2 + 32 * h, mr), t[h]);
    for (int c = 0; c < 4; ++c) aq[c] = as_short8(vload8(0, &t[c / 2][8 * (c % 2)]));
    // rows past the expert read another row's scale; their dot is 0 and the store clips them
    const float invl = native_recip(TOF(SA[(size_t)s * LDSA(G) + min(row0 + mr + (int)get_sub_group_local_id(), G - 1)]));
    for (int r = 0; r < 8; ++r) inv[r] = sub_group_broadcast(invl, r);
}

#ifdef BC8_REGISTER
inline int8 bc8_register_operand(uint mask, uint signs) {
    // LUT index: presence in bits 0:1, next two compact signs in bits 2:3.
    const uint index = get_sub_group_local_id();
    const uint first = index & 1u;
    const uint low = first ? (index & 4u ? 255u : 1u) : 0u;
    const uint high = index & 2u ? (index & (4u << first) ? 255u : 1u) : 0u;
    const uint table = (low | (high << 8)) * 0x10001u;
    uint2 indices = 0;
#pragma unroll
    for (int pair = 0; pair < 16; ++pair) {
        const uint rank = popcount(mask & ((1u << (2 * pair)) - 1u));
        const uint key = ((mask >> (2 * pair)) & 3u) | (((signs >> rank) & 3u) << 2);
        indices[pair / 8] |= key << (4 * (pair % 8));
    }
        return lookup_pairs(table, indices);
}

inline void bc8_register_step(const short8 activation[MB][4], const float inverse[MB][8],
        const __global uint *weights, const __global uchar *scales, int N, int K, int n0, int step,
        uint ranks[NB], float multiplier, float8 accum[MB][NB]) {
    const size_t bitmap_words = (size_t)(K / 32) * N;
    const __global uint *signs = weights + bitmap_words + N;
#pragma unroll
    for (int column = 0; column < NB; ++column) {
        const int start = n0 + 16 * column;
        if (start >= N) continue;
        const uint offset = weights[bitmap_words + start + get_sub_group_local_id()];
        uint bitmap[4];
        intel_sub_group_2d_block_read_32b_4r16x1c((__global void *)weights, N * 4, K / 32, N * 4,
                (int2)(start, step * 4), bitmap);
        const float scale = e4m3_to_float(e4m3_byte_2d(scales, N, K, start, step)) * multiplier;
        int8 dot[MB];
#pragma unroll
        for (int row = 0; row < MB; ++row) dot[row] = 0;
#pragma unroll
        for (int half_step = 0; half_step < 2; ++half_step) {
            const uint base = ranks[column] >> 5;
            const uint3 window = gather3(signs, offset, base);
#pragma unroll
            for (int part = 0; part < 2; ++part) {
                const int chunk = 2 * half_step + part;
                const int8 operand = bc8_register_operand(bitmap[chunk], sign_win(window, base, ranks[column]));
                ranks[column] += popcount(bitmap[chunk]);
#pragma unroll
                for (int row = 0; row < MB; ++row)
                    dot[row] = intel_sub_group_i8_i8_matrix_mad_k32(activation[row][chunk], operand, dot[row]);
            }
        }
#pragma unroll
        for (int row = 0; row < MB; ++row)
            accum[row][column] += convert_float8(dot[row]) * (scale * vload8(0, inverse[row]));
    }
}

inline void bc8_register_down(const __global char *Aq, const __global dt *SA, const __global uint *weights,
        const __global uchar *scales, int G, int row0, int M, int N, int K, int m0, int n0,
        float multiplier, float8 accum[MB][NB]) {
    uint ranks[NB] = {0};
    for (int step = 0; step < K / GS; ++step) {
        short8 activation[MB][4];
        float inverse[MB][8];
#pragma unroll
        for (int row = 0; row < MB; ++row)
            bc8_a(Aq, SA, G, row0, M, K, m0 + 8 * row, step, activation[row], inverse[row]);
        bc8_register_step(activation, inverse, weights, scales, N, K, n0, step, ranks, multiplier, accum);
    }
}
#elif defined(INT2_VIA_SHFL) || defined(INT2_VIA_S8)
inline void bc8_accumulate(const short8 activation[MB][4], const float inverse[MB][8],
    __local uint *weights, const float scales[NB], float8 accum[MB][NB]) {
#pragma unroll
    for (int column = 0; column < NB; ++column) {
    int8 dot[MB];
#pragma unroll
    for (int row = 0; row < MB; ++row) dot[row] = 0;
#pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
        __local uint *src = weights + column * UNIT_DW + chunk * 32;
        const int8 operand = expand_s2((int2)(intel_sub_group_block_read(src), intel_sub_group_block_read(src + 16)));
#pragma unroll
        for (int row = 0; row < MB; ++row)
        dot[row] = intel_sub_group_i8_i8_matrix_mad_k32(activation[row][chunk], operand, dot[row]);
    }
#pragma unroll
    for (int row = 0; row < MB; ++row)
        accum[row][column] += convert_float8(dot[row]) * (scales[column] * vload8(0, inverse[row]));
    }
}
#else
inline int8 bc8_dot(const short8 *aq, __local const uint *w) {
    int8 ia = 0;
    for (int c = 0; c < 4; ++c)
        ia = INT2_MAD(aq[c],
                (int2)(intel_sub_group_block_read((__local uint *)(w + 2 * c * 16)),
                       intel_sub_group_block_read((__local uint *)(w + (2 * c + 1) * 16))), ia);
    return ia;
}
#endif

#define GU_UNITS (2 * WG_COLS)
#define GU_UPS ((GU_UNITS + NSG - 1) / NSG)

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_i8_moe_gate_up_wg(const __global int *meta, const __global char *Xsq, const __global dt *SA,
        const __global uint *Bg_all, const __global uint *Og, const __global uchar *Sg_all,
        const __global uint *Bu_all, const __global uint *Ou, const __global uchar *Su_all, __global dt *H_all,
        int G, int N, int K) {
    BC8_TILE
    const size_t so = (size_t)e * E4M3_S_BYTES(K, N), bw = (size_t)(K / 32) * N;
    const __global uint *Bg = Bg_all + Og[e], *Bu = Bu_all + Ou[e];
    const __global uchar *Sg = Sg_all + so, *Su = Su_all + so;
    const __global char *Aq = Xsq + (size_t)row0 * K;

    float8 ag[MB][NB] = {0}, au[MB][NB] = {0};
#ifdef BC8_REGISTER
    if (m0 >= M || n0 >= N) return;
    uint gate_rank[NB] = {0}, up_rank[NB] = {0};
    for (int step = 0; step < K / GS; ++step) {
        short8 activation[MB][4];
        float inverse[MB][8];
#pragma unroll
        for (int row = 0; row < MB; ++row)
            bc8_a(Aq, SA, G, row0, M, K, m0 + 8 * row, step, activation[row], inverse[row]);
        bc8_register_step(activation, inverse, Bg, Sg, N, K, n0, step, gate_rank, 1.0f, ag);
        bc8_register_step(activation, inverse, Bu, Su, N, K, n0, step, up_rank, 1.0f, au);
    }
#else
    __local uchar lut[256];
    __local uint slm[2 * GU_UNITS * UNIT_DW];
    build_lut8(lut);
    uint off[GU_UPS], rank[GU_UPS];
    for (int t = 0; t < GU_UPS; ++t) {
        const int u = sg + t * NSG, n = nwg + 16 * (u % WG_COLS);
        off[t] = u < GU_UNITS && n < N ? ((u / WG_COLS) ? Bu : Bg)[bw + n + lane] : 0u;
        rank[t] = 0u;
    }

    for (int s = 0; s < K / GS; ++s) {
        __local uint *buf = slm + (s & 1) * GU_UNITS * UNIT_DW;
        for (int t = 0; t < GU_UPS; ++t) {
            const int u = sg + t * NSG, n = nwg + 16 * (u % WG_COLS);
            if (u < GU_UNITS && n < N)
                bc8_decode(lut, buf + u * UNIT_DW, (u / WG_COLS) ? Bu : Bg, N, K, n, s * GS, off[t], &rank[t]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (m0 < M) {
            float sg_[NB], su_[NB];
            for (int j = 0; j < NB; ++j) {
                sg_[j] = e4m3_to_float(e4m3_byte_2d(Sg, N, K, n0 + 16 * j, s));
                su_[j] = e4m3_to_float(e4m3_byte_2d(Su, N, K, n0 + 16 * j, s));
            }
#if defined(INT2_VIA_SHFL) || defined(INT2_VIA_S8)
            short8 activation[MB][4];
            float inverse[MB][8];
#pragma unroll
            for (int row = 0; row < MB; ++row)
                bc8_a(Aq, SA, G, row0, M, K, m0 + 8 * row, s, activation[row], inverse[row]);
            __local uint *gate = buf + (sg % WG_N) * NB * UNIT_DW;
            bc8_accumulate(activation, inverse, gate, sg_, ag);
            bc8_accumulate(activation, inverse, gate + WG_COLS * UNIT_DW, su_, au);
#else
#pragma unroll
            for (int i = 0; i < MB; ++i) {
                short8 aq[4];
                float inv[8];
                bc8_a(Aq, SA, G, row0, M, K, m0 + 8 * i, s, aq, inv);
                for (int j = 0; j < NB; ++j) {
                    const int jb = (sg % WG_N) * NB + j;
                    const float8 fg = convert_float8(bc8_dot(aq, buf + jb * UNIT_DW));
                    const float8 fu = convert_float8(bc8_dot(aq, buf + (WG_COLS + jb) * UNIT_DW));
                    for (int r = 0; r < 8; ++r) {
                        ag[i][j][r] += fg[r] * (sg_[j] * inv[r]);
                        au[i][j][r] += fu[r] * (su_[j] * inv[r]);
                    }
                }
            }
#endif
        }
    }

    if (m0 >= M) return;
#endif
    __global dt *Hs = H_all + (size_t)row0 * N;
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) {
            float8 v;
            for (int r = 0; r < 8; ++r) {
                const float g = ag[i][j][r] * SCALE_MUL;
                v[r] = g * sigmoid_x(g) * (au[i][j][r] * SCALE_MUL);
            }
            __asm__ volatile("" : "+rw"(v));
            epi_store8x16(Hs, 0, 0, M, N, m0 + 8 * i, n0 + 16 * j, v);
        }
}

#define DN_UPS ((WG_COLS + NSG - 1) / NSG)

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_i8_moe_down_combine_wg(const __global int *meta, const __global int *perm, const __global dt *RW,
        const __global char *Hq, const __global dt *SA, const __global uint *B_all, const __global uint *O,
        const __global uchar *S_all, __global float *O32, int G, int N, int K) {
    BC8_TILE
    const __global uint *B = B_all + O[e];
    const __global uchar *S = S_all + (size_t)e * E4M3_S_BYTES(K, N);
    const __global char *Aq = Hq + (size_t)row0 * K;
    const size_t bw = (size_t)(K / 32) * N;

    float8 acc[MB][NB] = {0};
#ifdef BC8_REGISTER
    if (m0 >= M || n0 >= N) return;
    bc8_register_down(Aq, SA, B, S, G, row0, M, N, K, m0, n0, 1.0f, acc);
#else
    __local uchar lut[256];
    __local uint slm[2 * WG_COLS * UNIT_DW];
    build_lut8(lut);
    uint off[DN_UPS], rank[DN_UPS];
    for (int t = 0; t < DN_UPS; ++t) {
        const int u = sg + t * NSG, n = nwg + 16 * u;
        off[t] = u < WG_COLS && n < N ? B[bw + n + lane] : 0u;
        rank[t] = 0u;
    }

    for (int s = 0; s < K / GS; ++s) {
        __local uint *buf = slm + (s & 1) * WG_COLS * UNIT_DW;
        for (int t = 0; t < DN_UPS; ++t) {
            const int u = sg + t * NSG, n = nwg + 16 * u;
            if (u < WG_COLS && n < N) bc8_decode(lut, buf + u * UNIT_DW, B, N, K, n, s * GS, off[t], &rank[t]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (m0 < M) {
            float sb[NB];
            for (int j = 0; j < NB; ++j) sb[j] = e4m3_to_float(e4m3_byte_2d(S, N, K, n0 + 16 * j, s));
#if defined(INT2_VIA_SHFL) || defined(INT2_VIA_S8)
            short8 activation[MB][4];
            float inverse[MB][8];
#pragma unroll
            for (int row = 0; row < MB; ++row)
                bc8_a(Aq, SA, G, row0, M, K, m0 + 8 * row, s, activation[row], inverse[row]);
            bc8_accumulate(activation, inverse, buf + (sg % WG_N) * NB * UNIT_DW, sb, acc);
#else
#pragma unroll
            for (int i = 0; i < MB; ++i) {
                short8 aq[4];
                float inv[8];
                bc8_a(Aq, SA, G, row0, M, K, m0 + 8 * i, s, aq, inv);
                for (int j = 0; j < NB; ++j) {
                    const float8 f = convert_float8(bc8_dot(aq, buf + ((sg % WG_N) * NB + j) * UNIT_DW));
                    for (int r = 0; r < 8; ++r) acc[i][j][r] += f[r] * (sb[j] * inv[r]);
                }
            }
#endif
        }
    }

#endif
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

// down without the atomics: Y[p] = H[p] . down_e (sorted rows, DT with -DY16), then int2_moe_combine applies the
// routing weights and sums the top-k rows of each token
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_i8_moe_down_y_wg(const __global int *meta, const __global char *Hq, const __global dt *SA,
        const __global uint *B_all, const __global uint *O, const __global uchar *S_all, __global ct *Y, int G, int N,
        int K) {
    BC8_TILE
    const __global uint *B = B_all + O[e];
    const __global uchar *S = S_all + (size_t)e * E4M3_S_BYTES(K, N);
    const __global char *Aq = Hq + (size_t)row0 * K;
    const size_t bw = (size_t)(K / 32) * N;

    float8 acc[MB][NB] = {0};
#ifdef BC8_REGISTER
    if (m0 >= M || n0 >= N) return;
    bc8_register_down(Aq, SA, B, S, G, row0, M, N, K, m0, n0, SCALE_MUL, acc);
#else
    __local uchar lut[256];
    __local uint slm[2 * WG_COLS * UNIT_DW];
    build_lut8(lut);
    uint off[DN_UPS], rank[DN_UPS];
    for (int t = 0; t < DN_UPS; ++t) {
        const int u = sg + t * NSG, n = nwg + 16 * u;
        off[t] = u < WG_COLS && n < N ? B[bw + n + lane] : 0u;
        rank[t] = 0u;
    }

    for (int s = 0; s < K / GS; ++s) {
        __local uint *buf = slm + (s & 1) * WG_COLS * UNIT_DW;
        for (int t = 0; t < DN_UPS; ++t) {
            const int u = sg + t * NSG, n = nwg + 16 * u;
            if (u < WG_COLS && n < N) bc8_decode(lut, buf + u * UNIT_DW, B, N, K, n, s * GS, off[t], &rank[t]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (m0 < M) {
            float sb[NB];
            for (int j = 0; j < NB; ++j) sb[j] = e4m3_to_float(e4m3_byte_2d(S, N, K, n0 + 16 * j, s)) * SCALE_MUL;
#if defined(INT2_VIA_SHFL) || defined(INT2_VIA_S8)
            short8 activation[MB][4];
            float inverse[MB][8];
#pragma unroll
            for (int row = 0; row < MB; ++row)
                bc8_a(Aq, SA, G, row0, M, K, m0 + 8 * row, s, activation[row], inverse[row]);
            bc8_accumulate(activation, inverse, buf + (sg % WG_N) * NB * UNIT_DW, sb, acc);
#else
#pragma unroll
            for (int i = 0; i < MB; ++i) {
                short8 aq[4];
                float inv[8];
                bc8_a(Aq, SA, G, row0, M, K, m0 + 8 * i, s, aq, inv);
                for (int j = 0; j < NB; ++j) {
                    const float8 f = convert_float8(bc8_dot(aq, buf + ((sg % WG_N) * NB + j) * UNIT_DW));
                    for (int r = 0; r < 8; ++r) acc[i][j][r] += f[r] * (sb[j] * inv[r]);
                }
            }
#endif
        }
    }

    if (m0 >= M) return;
#endif
    __global ct *Ys = Y + (size_t)row0 * N;
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) epi_store8x16(Ys, 0, 0, M, N, m0 + 8 * i, n0 + 16 * j, acc[i][j]);
}
