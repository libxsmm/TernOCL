// 5-bit weights with the numbers of ggml's Q5_0 (w = d * (q - 16), q in 0..31, one scale per 32 weights along K),
// fp16 activations, fp16 DPAS, fp32 accumulation. Repacked at load time into a GPU layout (5.5 bits per weight with
// fp16 scales, 5.25 with E4M3):
//
//   C[m,n] = DT( epi( sum_g d[g,n] * sum_{k in g} A[m,k] * (q[k,n] - 16) ) ),  g = k / 32
//
//   A  : fp16 [M, K] row-major                       C : fp16 [M, N] (fp32 with -DOUT_F32)
//   B4 : uint32 [K/8, N]  low 4 bits of q; word (k8, n): bits 4i..4i+3 = row 8 k8 + 2i,
//        bits 16+4i..16+4i+3 = row 8 k8 + 2i + 1 (i < 4)
//   B1 : uint32 [K/32, N] bit 4 of q; word (kb, n), register R = 2p + e of the group (rows 32 kb + 2R, 2R + 1):
//        rows 4p, 4p + 1 at bits (4 + rho_p) % 32, (20 + rho_p) % 32, rows 4p + 2, 4p + 3 at (8 + rho_p) % 32,
//        (24 + rho_p) % 32, rho_p = 0, 1, 2, 3, 8, 9, 10, 11 for p = 0..7
//   D  : fp16 [K/32, N] scales; with -DFP8S E4M3 uint32 [K/128, N], byte g = scale of group 4 s + g (x SCALE_MUL)
//
// Decode, one dword of the VNNI2 fp16 B operand (rows 2r, 2r+1 of a K16 chunk, low / high half): the two q values go
// into the low mantissa bits of a power of two where fp16 counts in steps of 1, so one fp16 subtract gives q - 16.
// Even nibbles (bits 0..3) use 0x6400 = 1024.0, odd nibbles are decoded in place at bits 4..7 with 0x5400 = 64.0
// (step 1/16): as_half(0x6400 | q) = 1024 + q, as_half(0x5400 | q << 4) = 64 + q. One shr 8 per B4 word serves
// nibbles 2, 3; one rotate of B1 by rho_p puts bit 4 of q of both registers of pair p in place (bits 4 / 20 and
// 8 / 24):
//   x = (w & 0x000F000F) | (u & 0x00100010) | 0x64006400,  v = as_half2(x) - 1040   (even register)
//   x = (w & 0x00F000F0) | (u & 0x01000100) | 0x54005400,  v = as_half2(x) - 80     (odd register)
// (two bfn and one packed sub per 2 weights, plus 11 shifts / rotates per 32 rows). The GEMV keeps v exact in the
// operand and applies d per 32-group to the fp32 DPAS partial; the GEMM folds d into the operand (one packed
// multiply), so its loop stays per K16 chunk.
//
//   q5_fp16_upcvt_gemv     M = 1 .. 8: SGM rows per sub-group, NSG_N sub-groups along N, LS K-slices reduced
//                          through SLM, U 128-K steps whose loads are issued before any compute
//   q5_fp16_upcvt_gemm_mt  prefill: MT_M x MT_N per sub-group, WG_M x WG_N sub-groups, 256 GRF
// Requires K % 128 == 0 and N % 16 == 0.
//
// Kernel selection: both kernels by default; a host that needs one kernel per program defines
// TERNOCL_SELECT_KERNELS and TERNOCL_KERNEL_<NAME> for each kernel it builds.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define MAD intel_sub_group_f16_f16_matrix_mad_k16
#define TOF(h) convert_float(as_half(h))
#define TOF8(h8) convert_float8(as_half8(h8))
#define TO_DT(x) as_ushort(convert_half(x))
#define TO_DT8(x) as_ushort8(convert_half8(x))
typedef ushort dt;  // raw fp16 bits

#include "epilogue.clh"
#ifdef FP8S
#include "e4m3.clh"
typedef uint sct;
#else
typedef ushort sct;
#endif
#ifndef SCALE_MUL
#define SCALE_MUL 1.0f
#endif

#define GS 128  // K per step: 4 scale groups of 32
#define SG_N 16

// batched launch (grid dimension 2, e.g. the per-head matrices of MLA's attn_k_b): matrix b of every operand
// follows matrix b - 1 contiguously (Bias is shared)
#define Q5_BATCH_OFFSETS                                                                      \
    {                                                                                         \
        const size_t bz = get_group_id(2);                                                    \
        A += bz * M * K;                                                                      \
        B4 += bz * (K / 8) * N;                                                               \
        B1 += bz * (K / 32) * N;                                                              \
        D += bz * (sizeof(sct) == 4 ? (K / 128) * N : (K / 32) * N);                         \
        C += bz * M * N;                                                                      \
        Other += bz * M * N;                                                                  \
    }

// x - 1040 / x - 80 (and x d) on the 8 operand registers as packed fp16, one SIMD32 instruction each (inline vISA:
// IGC otherwise splits the half2 ops into per-half moves)
#define Q5_SUB(r, c) "add (M1_NM, 32) BH(" #r ",0)<1> XH(" #r ",0)<1;1,0> " c ":hf\n"
#define Q5_SUB8 Q5_SUB(0, "0xE410") Q5_SUB(1, "0xD500") Q5_SUB(2, "0xE410") Q5_SUB(3, "0xD500") \
    Q5_SUB(4, "0xE410") Q5_SUB(5, "0xD500") Q5_SUB(6, "0xE410") Q5_SUB(7, "0xD500")
#define Q5_MUL(r) "mul (M1_NM, 32) BH(" #r ",0)<1> BH(" #r ",0)<1;1,0> DH(0,0)<1;1,0>\n"

// rotate right of B1 for register pair p
#define Q5_RHO(p) ((p) < 4 ? (p) : (p) + 4)

// rows 16h .. 16h+15 of a 32-row group (B4 words wa, wb; B1 word w1): the nibble words w8 (wa, wa >> 8, wb, wb >> 8)
// and the B1 rotations u of the 4 register pairs
inline void q5_src(uint wa, uint wb, uint w1, int h, uint4 *w8, uint4 *u) {
    *w8 = (uint4)(wa, wa >> 8, wb, wb >> 8);
#pragma unroll
    for (int pr = 0; pr < 4; ++pr) {
#ifdef DIAG_NO5  // negative control: drops bit 4 of q
        (*u)[pr] = 0;
#else
        (*u)[pr] = Q5_RHO(4 * h + pr) ? rotate(w1, (uint)(32 - Q5_RHO(4 * h + pr))) : w1;
#endif
    }
}

// per 16-bit half: x = (0x000F & w) | ((0x0010 & u) | 0x6400) (even register), (0x00F0 & w) | ((0x0100 & u) | 0x5400)
// (odd), two bfn ((s0 & s1) | s2: function 0xF8, vISA's truth table has s0 = 0xAA, s1 = 0xCC, s2 = 0xF0) on :uw with
// immediate masks, then the packed subtract
#define Q5_SRC_DECLS \
    ".decl WW v_type=G type=uw num_elts=128 align=GRF alias=<%1,0>\n" \
    ".decl UW v_type=G type=uw num_elts=128 align=GRF alias=<%2,0>\n" \
    ".decl XW v_type=G type=uw num_elts=256 align=GRF alias=<%0,0>\n"
#define Q5_PAIR(p, e, o) \
    "bfn.xF8 (M1_NM, 32) XW(" #e ",0)<1> 0x10:uw UW(" #p ",0)<1;1,0> 0x6400:uw\n" \
    "bfn.xF8 (M1_NM, 32) XW(" #e ",0)<1> 0xF:uw WW(" #p ",0)<1;1,0> XW(" #e ",0)<1;1,0>\n" \
    "bfn.xF8 (M1_NM, 32) XW(" #o ",0)<1> 0x100:uw UW(" #p ",0)<1;1,0> 0x5400:uw\n" \
    "bfn.xF8 (M1_NM, 32) XW(" #o ",0)<1> 0xF0:uw WW(" #p ",0)<1;1,0> XW(" #o ",0)<1;1,0>\n"
#define Q5_BITS8 Q5_PAIR(0, 0, 1) Q5_PAIR(1, 2, 3) Q5_PAIR(2, 4, 5) Q5_PAIR(3, 6, 7)
#define Q5_HF_OUT ".decl BH v_type=G type=hf num_elts=256 align=GRF alias=<%0,0>\n" \
    ".decl XH v_type=G type=hf num_elts=256 align=GRF alias=<%0,0>\n"

// -> the fp16 VNNI2 B operand of one K16 DPAS, q - 16 exactly (GEMV)
inline int8 q5_k16(uint wa, uint wb, uint w1, int h) {
    uint4 w8, u;
    q5_src(wa, wb, w1, h, &w8, &u);
    int8 b;
    __asm__("{\n" Q5_SRC_DECLS Q5_HF_OUT Q5_BITS8 Q5_SUB8 "}\n" : "=rw"(b) : "rw"(w8), "rw"(u));
    return b;
}

// the same x d (prefill GEMM); dd = fp16 d in both halves
inline int8 q5_k16_d(uint wa, uint wb, uint w1, int h, uint dd) {
#ifdef DIAG_NODEC  // timing diagnostic only (wrong results): raw words as the operand
    return (int8)(wa, wb, w1, dd, wa ^ dd, wb ^ dd, w1 ^ wa, dd ^ wb);
#endif
    uint4 w8, u;
    q5_src(wa, wb, w1, h, &w8, &u);
    int8 b;
#ifdef DIAG_NOMUL  // timing diagnostic only (wrong results): no x d
    __asm__("{\n" Q5_SRC_DECLS Q5_HF_OUT Q5_BITS8 Q5_SUB8 "}\n" : "=rw"(b) : "rw"(w8), "rw"(u));
    return b;
#endif
    __asm__("{\n" Q5_SRC_DECLS Q5_HF_OUT ".decl DH v_type=G type=hf num_elts=32 align=GRF alias=<%3,0>\n" Q5_BITS8
            Q5_SUB8 Q5_MUL(0) Q5_MUL(1) Q5_MUL(2) Q5_MUL(3) Q5_MUL(4) Q5_MUL(5) Q5_MUL(6) Q5_MUL(7) "}\n"
            : "=rw"(b) : "rw"(w8), "rw"(u), "rw"(dd));
    return b;
}

// one 128-K step of the 16-column block at n0: 16 B4 words, 4 B1 words
inline void load_w(const __global uint *B4, const __global uint *B1, int N, int K, int n0, int s, __private uint *w4,
        __private uint *w1) {
    intel_sub_group_2d_block_read_32b_16r16x1c((__global void *)B4, N * 4, K / 8, N * 4, (int2)(n0, 16 * s), w4);
    intel_sub_group_2d_block_read_32b_4r16x1c((__global void *)B1, N * 4, K / 32, N * 4, (int2)(n0, 4 * s), w1);
}

// raw scales of the 4 groups of step s for column n0 + lane: fp16 bits, or the 4 E4M3 bytes in one word
#ifdef FP8S
#define SC_T uint
#define LOAD_SC(D, N, K, n0, s, sc) \
    intel_sub_group_2d_block_read_32b_1r16x1c((__global void *)(D), (N) * 4, (K) / GS, (N) * 4, (int2)(n0, s), &(sc))
#define SC_F(sc, g) e4m3_to_float(((sc) >> (8 * (g))) & 0xffu)
#define SC_H(sc, g) as_half(e4m3_to_hbits(((sc) >> (8 * (g))) & 0xffu))
#else
#define SC_T ushort4
#define LOAD_SC(D, N, K, n0, s, sc) \
    intel_sub_group_2d_block_read_16b_4r16x1c((__global void *)(D), (N) * 2, (K) / 32, (N) * 2, (int2)(n0, 4 * (s)), \
            (__private ushort *)&(sc))
#define SC_F(sc, g) TOF((sc)[g])
#define SC_H(sc, g) as_half((sc)[g])
#endif
#ifdef DIAG_D0  // negative control: every group uses the scale of group 0
#define SC_G(g) 0
#else
#define SC_G(g) (g)
#endif

// ---------------------------------------------------------------------------
// GEMV / small M
#ifndef SGM
#define SGM 1
#endif
#ifndef NSG_N
#define NSG_N 2
#endif
#ifndef LS
#define LS 2
#endif
#ifndef U
#define U 2
#endif

#if SGM == 1
typedef short a_t;
typedef float acc_t;
#elif SGM == 2
typedef short2 a_t;
typedef float2 acc_t;
#elif SGM == 4
typedef short4 a_t;
typedef float4 acc_t;
#elif SGM == 8
typedef short8 a_t;
typedef float8 acc_t;
#else
#error "SGM must be 1, 2, 4 or 8"
#endif

inline acc_t q5_step(acc_t acc, const __private uint *w4, const __private uint *w1, SC_T sc,
        const __private ushort8 *ar) {
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        acc_t p = 0.0f;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int c = 2 * g + h;
            a_t a;
#if SGM == 1
            a = as_short(ar[0][c]);
#else
            for (int r = 0; r < SGM; ++r) a[r] = as_short(ar[r][c]);
#endif
            p = MAD(a, q5_k16(w4[2 * c], w4[2 * c + 1], w1[g], h), p);
        }
        acc += p * SC_F(sc, SC_G(g));
    }
    return acc;
}

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_Q5_FP16_UPCVT_GEMV)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(SG_N * NSG_N * LS, 1, 1)))
__kernel void q5_fp16_upcvt_gemv(const __global dt *A, const __global uint *B4, const __global uint *B1,
        const __global sct *D, __global ct *C, EPI_ARGS, int M, int N, int K) {
    Q5_BATCH_OFFSETS
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int sgn = sg % NSG_N;
    const int sgk = sg / NSG_N;
    const int n0 = (get_group_id(0) * NSG_N + sgn) * SG_N;
    const int m0 = get_group_id(1) * SGM;

    const int nsteps = K / GS;
    const int per = (nsteps + LS - 1) / LS;
    const int s_begin = sgk * per;
    const int s_end = min(nsteps, s_begin + per);

    acc_t acc = 0.0f;
    if (n0 < N) {
        int s = s_begin;
        for (; s + U <= s_end; s += U) {
            uint w4[U][16], w1[U][4];
            SC_T sc[U];
            ushort8 ar[U][SGM];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                load_w(B4, B1, N, K, n0, s + u, w4[u], w1[u]);
                LOAD_SC(D, N, K, n0, s + u, sc[u]);
                for (int r = 0; r < SGM; ++r)
                    ar[u][r] = (SGM == 1 || m0 + r < M)
                            ? intel_sub_group_block_read_us8((const __global ushort *)(A + (size_t)(m0 + r) * K + (s + u) * GS))
                            : (ushort8)0;
            }
#pragma unroll
            for (int u = 0; u < U; ++u) acc = q5_step(acc, w4[u], w1[u], sc[u], ar[u]);
        }
        for (; s < s_end; ++s) {
            uint w4[16], w1[4];
            SC_T sc;
            ushort8 ar[SGM];
            load_w(B4, B1, N, K, n0, s, w4, w1);
            LOAD_SC(D, N, K, n0, s, sc);
            for (int r = 0; r < SGM; ++r)
                ar[r] = (SGM == 1 || m0 + r < M)
                        ? intel_sub_group_block_read_us8((const __global ushort *)(A + (size_t)(m0 + r) * K + s * GS))
                        : (ushort8)0;
            acc = q5_step(acc, w4, w1, sc, ar);
        }
    }

#if LS > 1
    __local float red[(LS - 1) * NSG_N * SGM * SG_N];
    if (sgk > 0) {
        __local float *dst = red + (((sgk - 1) * NSG_N + sgn) * SGM) * SG_N;
#if SGM == 1
        dst[lane] = acc;
#else
        for (int r = 0; r < SGM; ++r) dst[r * SG_N + lane] = acc[r];
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgk > 0) return;
    for (int j = 0; j < LS - 1; ++j) {
        const __local float *src = red + ((j * NSG_N + sgn) * SGM) * SG_N;
#if SGM == 1
        acc += src[lane];
#else
        for (int r = 0; r < SGM; ++r) acc[r] += src[r * SG_N + lane];
#endif
    }
#endif

    if (n0 >= N) return;
    for (int r = 0; r < SGM; ++r)
        if (m0 + r < M) {
            const size_t i = (size_t)(m0 + r) * N + n0 + lane;
#if SGM == 1
            const float v = acc * SCALE_MUL;
#else
            const float v = acc[r] * SCALE_MUL;
#endif
            C[i] = CT_STORE(epi(v, epi_in(Other, Bias, i, n0 + lane)));
        }
}
#endif

// ---------------------------------------------------------------------------
// Prefill GEMM: per 128-K step each 16-column block's weights are loaded once, and per K16 chunk dequantized once
// (x d) and reused for all MT_M/8 DPAS row blocks. 2D block I/O zero-fills reads and clips writes outside the
// matrix, so any M works.
#ifndef MT_M
#define MT_M 32
#endif
#ifndef MT_N
#define MT_N 32
#endif
#ifndef WG_M
#define WG_M 4
#endif
#ifndef WG_N
#define WG_N 4
#endif
#define MB (MT_M / 8)
#define NB (MT_N / 16)
#ifndef PF
#define PF 1  // weight prefetch distance in 128-K steps (0 = off)
#endif
#ifndef PFA
#define PFA 0  // prefetch the next step's A tile
#endif
// A rows per 2D block read (8, 16 or 32, dividing MT_M) and K per read (32, or 16 for MT_M > 64)
#ifndef AR
#define AR (MT_M % 32 == 0 ? 32 : (MT_M % 16 == 0 ? 16 : 8))
#endif
#ifndef AK
#define AK (MT_M <= 64 ? 32 : 16)
#endif
#if AK == 32
#if AR == 32
#define A_READ intel_sub_group_2d_block_read_16b_32r16x2c
#elif AR == 16
#define A_READ intel_sub_group_2d_block_read_16b_16r16x2c
#else
#define A_READ intel_sub_group_2d_block_read_16b_8r16x2c
#endif
#else
#if AR == 32
#define A_READ intel_sub_group_2d_block_read_16b_32r16x1c
#elif AR == 16
#define A_READ intel_sub_group_2d_block_read_16b_16r16x1c
#else
#define A_READ intel_sub_group_2d_block_read_16b_8r16x1c
#endif
#endif

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_Q5_FP16_UPCVT_GEMM_MT)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void q5_fp16_upcvt_gemm_mt(const __global dt *A, const __global uint *B4, const __global uint *B1,
        const __global sct *D, __global ct *C, EPI_ARGS, int M, int N, int K) {
    Q5_BATCH_OFFSETS
    const int sg = get_sub_group_id();
    const int m0 = (get_group_id(1) * WG_M + sg / WG_N) * MT_M;
    const int n0 = (get_group_id(0) * WG_N + sg % WG_N) * MT_N;

    float8 acc[MB][NB];
#pragma unroll
    for (int i = 0; i < MB; ++i)
#pragma unroll
        for (int j = 0; j < NB; ++j) acc[i][j] = 0.0f;

    for (int s = 0; s < K / GS; ++s) {
#if PF > 0
        if (s + PF < K / GS)
#pragma unroll
            for (int j = 0; j < NB; ++j) {
                intel_sub_group_2d_block_prefetch_32b_16r16x1c((__global void *)B4, N * 4, K / 8, N * 4,
                        (int2)(n0 + 16 * j, 16 * (s + PF)));
                intel_sub_group_2d_block_prefetch_32b_4r16x1c((__global void *)B1, N * 4, K / 32, N * 4,
                        (int2)(n0 + 16 * j, 4 * (s + PF)));
            }
#endif
#if PFA
        if (s + 1 < K / GS)
#pragma unroll
            for (int i = 0; i < MT_M / 8; ++i)
#pragma unroll
                for (int c = 0; c < 4; ++c)
                    intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void *)A, K * 2, M, K * 2,
                            (int2)((s + 1) * GS + 32 * c, m0 + 8 * i));
#endif
        uint w4[NB][16], w1[NB][4];
        uint dd[NB][4];
#pragma unroll
        for (int j = 0; j < NB; ++j) {
            load_w(B4, B1, N, K, n0 + 16 * j, s, w4[j], w1[j]);
            SC_T sc;
            LOAD_SC(D, N, K, n0 + 16 * j, s, sc);
            for (int g = 0; g < 4; ++g) dd[j][g] = (uint)as_ushort(SC_H(sc, SC_G(g))) * 0x10001u;
        }
#pragma unroll
        for (int c2 = 0; c2 < GS / AK; ++c2) {
            ushort a[MT_M / AR][AK / 16 * AR];
#pragma unroll
            for (int i = 0; i < MT_M / AR; ++i)
                A_READ((__global void *)A, K * 2, M, K * 2, (int2)(s * GS + AK * c2, m0 + AR * i), a[i]);
#pragma unroll
            for (int h = 0; h < AK / 16; ++h)
#pragma unroll
                for (int j = 0; j < NB; ++j) {
                    const int c = AK / 16 * c2 + h;
                    const int8 b = q5_k16_d(w4[j][2 * c], w4[j][2 * c + 1], w1[j][c / 2], c % 2, dd[j][c / 2]);
#pragma unroll
                    for (int i = 0; i < MB; ++i)
                        acc[i][j] = MAD(as_short8(vload8(0, &a[i / (AR / 8)][h * AR + 8 * (i % (AR / 8))])), b,
                                acc[i][j]);
                }
        }
    }

#pragma unroll
    for (int i = 0; i < MB; ++i)
#pragma unroll
        for (int j = 0; j < NB; ++j) {
            float8 v = acc[i][j] * SCALE_MUL;
            __asm__ volatile("" : "+rw"(v));  // keeps the output conversion out of the K loop (spills)
            epi_store8x16(C, Other, Bias, M, N, m0 + 8 * i, n0 + 16 * j, v);
        }
}
#endif
