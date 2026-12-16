// OpenCL port of the xetla int2 x int8 DPAS GEMM/GEMV
// (xetla/include/experimental/group/gemm/impl/int2_fp16_dpas_xmx_xe.hpp and
//  int2_bf16_dpas_xmx_xe.hpp, driver xetla/int2_fp16_dpas_fp16scales_fast_test):
//
//   C[m,n] = DT( sum_g  float(sum_{k in g} q[m,k] * code(B[k,n]))
//                       * (SB[g,n] * (1 / SA[g,m])) )
//   q[m,k] = sat_int8_rtz(A[m,k] * SA[g,m]),  SA[g,m] = DT(127 / absmax_g(A[m,:]))
//
//   A  : DT [M, K] row-major             SA : DT [K/128, LDSA(M)]
//   B  : uint32 [K/16, N], word (kp, n) holds the 2-bit two's-complement codes
//        of K rows 16*kp .. 16*kp+15 of column n (row 16*kp+j at bits 2j..2j+1)
//   SB : DT [K/128, N]                   C  : DT [M, N]
//   Aq : int8 [M, K] (QMODE 0 only)
//
// DT is fp16, or bf16 with -DBF16 (xetla's fp16 / bf16 variants).
// Native s8 x s2 by default; for Xe3P use -DINT2_VIA_SHFL (register LUT) or -DINT2_VIA_S8 (arithmetic).
// Per lane (= column) the int2 B
// operand is two consecutive words of the layout above, i.e. K = 32.
// int32 accumulation within a 128-group, fp32 rescale per group, DT store.
//
// QMODE (A quantization):
//   0  upfront : quant_a writes SA and int8 Aq; the GEMM reads int8 A
//      (pure OpenCL)
//   1  xetla   : quant_a writes SA only (xetla external_scale_a_calc=1); the
//      GEMM quantizes the DT A tile on the fly with xetla's instruction
//      sequence (inline vISA, quant8x32)
// A quantized A tile is reused for every 16-column DPAS block of the
// sub-group tile, and B (never converted) for every 8-row block.

// Kernel selection: every kernel in this file is built by default. A host that
// needs one kernel per program (e.g. OpenVINO's kernels_cache) defines
// TERNOCL_SELECT_KERNELS and TERNOCL_KERNEL_<NAME> for each kernel it builds.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

typedef ushort dt;  // raw DT bits
#ifdef BF16
#define TOF(h) as_float((uint)(h) << 16)
#define TOF2(h2) ((float2)(as_float((h2) << 16), as_float((h2) & 0xffff0000u)))
#define TOF8(h8) as_float8(convert_uint8(h8) << 16)
#define TO_DT(x) intel_convert_bfloat16_as_ushort(x)
#define TO_DT8(x) intel_convert_bfloat168_as_ushort8(x)
#else
#define TOF(h) convert_float(as_half(h))
#define TOF2(h2) convert_float2(as_half2(h2))
#define TOF8(h8) convert_float8(as_half8(h8))
#define TO_DT(x) as_ushort(convert_half(x))
#define TO_DT8(x) as_ushort8(convert_half8(x))
#endif

#include "epilogue.clh"

// -DFP8S: SB is E4M3 in the step-pair layout of common/e4m3.clh, converted to fp32 per column and step
#ifdef FP8S
#include "e4m3.clh"
typedef uchar sbt;
#define SB_ROW(s) e4m3_to_float(e4m3_byte(SB, N, n0, (s)))
#else
typedef dt sbt;
#define SB_ROW(s) TOF(intel_sub_group_block_read_us((const __global ushort *)(SB + (size_t)(s) * N + n0)))
#endif

#ifndef QMODE
#define QMODE 1
#endif
#define GS 128
// SA row pitch, padded so SA is a valid 2D block surface (pitch % 64 B == 0)
#define LDSA(M) (((M) + 31) & ~31)
#define EPS 1.1920928955078125e-07f  /* FLT_EPSILON, xetla absmax init */

// GEMV path: two DT -> two int8, rounded to nearest even: + 1.5 * 2^23 rounds
// into the low mantissa bits (|f * sa| <= 127.5), whose low byte is the int8
inline short q2(uint h2, float sa) {
    const float2 f = TOF2(h2);
    const uint u0 = as_uint(fma(f.s0, sa, 12582912.0f));
    const uint u1 = as_uint(fma(f.s1, sa, 12582912.0f));
    return as_short((ushort)((u0 & 0xffu) | ((u1 & 0xffu) << 8)));
}

// xetla's elemwise_scale_{fp16,bf16}_to_int8 on one 8-row x 32-K block, on the
// row-contiguous registers (SIMT code would split and re-pair every pair).
// a: row r = a[r] (lane l holds K 2l, 2l+1); lane r of sal = scale of row r.
// SIMD32 NoMask like xetla: call only from convergent code.
#ifdef BF16
#define A2F(r, g) "shl (M1_NM, 32) TD(" #g ",0)<1> AW(" #r ",0)<1;1,0> 0x10:uw\n"
#else
#define A2F(r, g) "mov (M1_NM, 32) T(" #g ",0)<1> AH(" #r ",0)<1;1,0>\n"
#endif
inline short8 quant8x32(uint8 a, float sal) {
    short8 q;
    __asm__ volatile("{\n"
        ".decl AH v_type=G type=hf num_elts=256 align=GRF alias=<%1,0>\n"
        ".decl AW v_type=G type=uw num_elts=256 align=GRF alias=<%1,0>\n"
        ".decl QB v_type=G type=b num_elts=256 align=GRF alias=<%0,0>\n"
        ".decl T v_type=G type=f num_elts=256 align=GRF\n"
        ".decl TD v_type=G type=ud num_elts=256 align=GRF alias=<T,0>\n"
        ".decl TB v_type=G type=b num_elts=1024 align=GRF alias=<T,0>\n"
// a * sal + 1.5 * 2^23 rounds to nearest even into the low mantissa bits
// (|a * sal| <= 127.5); the low byte of each float is the int8.
#define QROW(r, g, orow, ocol) \
        A2F(r, g) \
        "mad (M1_NM, 32) T(" #g ",0)<1> T(" #g ",0)<1;1,0> %2(0," #r ")<0;1,0> 0x4b400000:f\n" \
        "mov (M1_NM, 32) QB(" #orow "," #ocol ")<1> TB(" #g ",0)<4;1,0>\n"
        QROW(0, 0, 0,0) QROW(1, 2, 0,32) QROW(2, 4, 1,0) QROW(3, 6, 1,32)
        QROW(4, 8, 2,0) QROW(5, 10, 2,32) QROW(6, 12, 3,0) QROW(7, 14, 3,32)
#undef QROW
        "}\n" : "=rw"(q) : "rw"(a), "rw"(sal));
    return q;
}

// ---------------------------------------------------------------------------
// Pre-kernel: one sub-group per (row, 128-group). SA always, Aq if WRITE_Q.
#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_QUANT_A)
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void quant_a(const __global dt *A, __global dt *SA,
        __global char *Aq, int M, int K) {
    const int lane = get_sub_group_local_id();
    const int g = get_global_id(0) / 16;
    const int m = get_global_id(1);
    if (g >= K / GS || m >= M) return;
#ifdef INT2_FP8_DPAS
    const size_t base = (size_t)m * K + g * GS;
    const ushort8 input = intel_sub_group_block_read_us8(A + base);
    uint2 packed;
    __asm__("{\n"
            ".decl Src v_type=G type=hf num_elts=128 align=GRF alias=<%1,0>\n"
            ".decl Dst v_type=G type=b num_elts=128 align=GRF alias=<%0,0>\n"
            "fcvt (M1_NM, 32) Dst(0,0)<1> Src(0,0)<1;1,0>\n"
            "fcvt (M1_NM, 32) Dst(0,32)<1> Src(1,0)<1;1,0>\n"
            "fcvt (M1_NM, 32) Dst(1,0)<1> Src(2,0)<1;1,0>\n"
            "fcvt (M1_NM, 32) Dst(1,32)<1> Src(3,0)<1;1,0>\n}\n"
            : "=rw"(packed) : "rw"(input));
    intel_sub_group_block_write2((__global uint *)(Aq + base), packed);
#else
    const size_t off = (size_t)m * K + g * GS + 8 * lane;
    const float8 a = TOF8(vload8(0, A + off));
    const float8 f = fabs(a);
    float mx = fmax(fmax(fmax(f.s0, f.s1), fmax(f.s2, f.s3)),
            fmax(fmax(f.s4, f.s5), fmax(f.s6, f.s7)));
    mx = sub_group_reduce_max(mx);
    const dt sh = TO_DT(127.0f / fmax(mx, EPS));
    if (lane == 0) SA[(size_t)g * LDSA(M) + m] = sh;
#ifdef WRITE_Q
    vstore8(convert_char8_sat_rte(a * TOF(sh)), 0, Aq + off);
#endif
#endif
}
#endif

// ---------------------------------------------------------------------------
// GEMV / small M. A sub-group owns 16 columns and SGM rows and walks its K
// slice in 128-steps: one 2D block read of 8 B words (4 DPAS of K = 32), one
// SB row, SGM A rows (quantized in registers for QMODE 1).
//   SGM rows per sub-group (1, 2, 4, 8)   NSG_N sub-groups along N
//   LS  K-slices per column block, reduced through SLM
//   U   128-steps whose loads are issued before any compute
#ifndef SGM
#define SGM 1
#endif
#ifndef NSG_N
#define NSG_N 2
#endif
#ifndef LS
#define LS 1
#endif
#ifndef U
#define U 2
#endif

#if SGM == 1
typedef short a_t;
typedef int ia_t;
typedef float fa_t;
#define CVT_F convert_float
#elif SGM == 2
typedef short2 a_t;
typedef int2 ia_t;
typedef float2 fa_t;
#define CVT_F convert_float2
#elif SGM == 4
typedef short4 a_t;
typedef int4 ia_t;
typedef float4 fa_t;
#define CVT_F convert_float4
#elif SGM == 8
typedef short8 a_t;
typedef int8 ia_t;
typedef float8 fa_t;
#define CVT_F convert_float8
#else
#error "SGM must be 1, 2, 4 or 8"
#endif

#if SGM == 1
#define EL(v, r) (v)
#else
#define EL(v, r) ((v)[r])
#endif

// Loads + quantizes the SGM x 128 A tile of step s: aq[c] = K 32c..32c+31,
// inv[r] = 1 / SA of row r.
inline void load_a(const __global dt *A, const __global char *Aq,
        const __global dt *SA, int M, int K, int m0, int s,
        __private a_t *aq, __private float *inv) {
#pragma unroll
    for (int r = 0; r < SGM; ++r) {
        const bool ok = m0 + r < M;
#if QMODE == 0
        const ushort4 v = ok ? intel_sub_group_block_read_us4(
                (const __global ushort *)(Aq + (size_t)(m0 + r) * K + s * GS)) : (ushort4)0;
        for (int c = 0; c < 4; ++c) EL(aq[c], r) = as_short(v[c]);
        inv[r] = ok ? native_recip(TOF(SA[(size_t)s * LDSA(M) + m0 + r])) : 0.0f;
#else
        const uint4 v = ok ? intel_sub_group_block_read4(
                (const __global uint *)(A + (size_t)(m0 + r) * K + s * GS)) : (uint4)0;
        const float sa = ok ? TOF(SA[(size_t)s * LDSA(M) + m0 + r]) : 0.0f;
        for (int c = 0; c < 4; ++c) EL(aq[c], r) = q2(v[c], sa);
        inv[r] = ok ? native_recip(sa) : 0.0f;
#endif
    }
}

#if defined(INT2_VIA_S8) && defined(INT2_VIA_SHFL)
#error "Select only one S2 expansion path"
#endif
#ifdef INT2_VIA_SHFL
#ifdef INT2_FP8_SCALE_CVT
inline float fp8_scale(ushort data, int step) {
    uint result;
    __asm__("{\n"
            ".decl Src v_type=G type=b num_elts=32 align=GRF alias=<%1,0>\n"
            ".decl Dst v_type=G type=hf num_elts=32 align=GRF alias=<%0,0>\n"
            "fcvt (M1_NM, 32) Dst(0,0)<1> Src(0,0)<1;1,0>\n}\n"
            : "=rw"(result) : "rw"(data));
    return convert_float(as_half((ushort)(result >> (16 * (step & 1)))));
}
#endif
inline uint s2_table() {
    // Each nibble indexes two signed bytes; both halves of a LUT lane must match.
    const uint index = get_sub_group_local_id();
#ifdef INT2_FP8_DPAS
    const uint low = (0xb8c03800u >> (8 * (index & 3u))) & 255u;
    const uint high = (0xb8c03800u >> (8 * (index >> 2))) & 255u;
#else
    const uint low = (index & 1u) | ((index & 2u) * 127u);
    const uint high = ((index >> 2) & 1u) | (((index >> 2) & 2u) * 127u);
#endif
    const uint entry = low | (high << 8);
    return entry * 0x10001u;
}
#define S2_LOOKUP(offset, word, byte) \
    "shfl_idx4 (M1_NM, 16) Out." #offset " LUT(0,0)<1;1,0> Index(" #word "," #byte ")<4;1,0>\n"
#define S2_EVEN(first, second) \
    S2_LOOKUP(0, first, 0) S2_LOOKUP(64, first, 1) S2_LOOKUP(128, first, 2) S2_LOOKUP(192, first, 3) \
    S2_LOOKUP(256, second, 0) S2_LOOKUP(320, second, 1) S2_LOOKUP(384, second, 2) S2_LOOKUP(448, second, 3)
#define S2_ODD(first, second) \
    S2_LOOKUP(512, first, 0) S2_LOOKUP(576, first, 1) S2_LOOKUP(640, first, 2) S2_LOOKUP(704, first, 3) \
    S2_LOOKUP(768, second, 0) S2_LOOKUP(832, second, 1) S2_LOOKUP(896, second, 2) S2_LOOKUP(960, second, 3)
inline int8 lookup_pairs(uint table, uint2 indices) {
    int8 operand;
    __asm__("{\n"
            ".decl Out v_type=G type=ud num_elts=128 align=GRF alias=<%0,0>\n"
            ".decl LUT v_type=G type=ud num_elts=16 align=GRF alias=<%1,0>\n"
            ".decl Index v_type=G type=ub num_elts=128 align=GRF alias=<%2,0>\n"
            S2_EVEN(0, 1)
            "}\n" : "=rw"(operand) : "rw"(table), "rw"(indices));
    return operand;
}
#ifdef INT2_PAIR_K
inline int16 lookup_two_chunks(uint table, uint4 indices) {
    int16 operands;
    __asm__("{\n"
            ".decl Out v_type=G type=ud num_elts=256 align=GRF alias=<%0,0>\n"
            ".decl LUT v_type=G type=ud num_elts=16 align=GRF alias=<%1,0>\n"
            ".decl Index v_type=G type=ub num_elts=256 align=GRF alias=<%2,0>\n"
            S2_EVEN(0, 1) S2_ODD(2, 3)
            "}\n" : "=rw"(operands) : "rw"(table), "rw"(indices));
    return operands;
}
#endif
#endif
#if defined(INT2_VIA_S8) || defined(INT2_VIA_SHFL)
inline int8 expand_s2(int2 packed) {
#ifdef INT2_VIA_SHFL
    return lookup_pairs(s2_table(), as_uint2(packed));
#else
    int8 operand;
#pragma unroll
    for (int word = 0; word < 2; ++word) {
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk) {
            const uint codes = as_uint(packed[word]) >> (8 * chunk);
            const uint pairs = ((codes & 255u) * 0x1001u) & 0x000f000fu;
            const uint bytes = (pairs | (pairs << 6)) & 0x03030303u;
            operand[4 * word + chunk] = as_int((bytes & 0x01010101u) | ((bytes & 0x02020202u) * 127u));
        }
    }
    return operand;
#endif
}
#define INT2_MAD(act, weights, sum) intel_sub_group_i8_i8_matrix_mad_k32(act, expand_s2(weights), sum)
#else
#define INT2_MAD intel_sub_group_i8_i2_matrix_mad_k32
#endif

inline fa_t step(fa_t acc, const __private uint *w, float sb,
        const __private a_t *aq, const __private float *inv) {
    ia_t ia = 0;
#if defined(INT2_VIA_SHFL) && !defined(INT2_SINGLE_BUFFER) && SGM == 1
    const uint8 packed = vload8(0, w);
    const uint table = s2_table();
    __asm__("{\n"
            ".decl Out v_type=G type=ud num_elts=256 align=GRF\n"
            ".decl LUT v_type=G type=ud num_elts=16 align=GRF alias=<%1,0>\n"
            ".decl Index v_type=G type=ub num_elts=512 align=GRF alias=<%2,0>\n"
            ".decl A0 v_type=G type=ud num_elts=8 align=GRF alias=<%3,0>\n"
            ".decl A1 v_type=G type=ud num_elts=8 align=GRF alias=<%4,0>\n"
            ".decl A2 v_type=G type=ud num_elts=8 align=GRF alias=<%5,0>\n"
            ".decl A3 v_type=G type=ud num_elts=8 align=GRF alias=<%6,0>\n"
            S2_EVEN(0, 1) "dpas.s8.s8.8.1 (M1_NM, 16) %0.0 %%null.0 Out.0 A0(0,0)\n"
            S2_ODD(2, 3)  "dpas.s8.s8.8.1 (M1_NM, 16) %0.0 %0.0 Out.512 A1(0,0)\n"
            S2_EVEN(4, 5) "dpas.s8.s8.8.1 (M1_NM, 16) %0.0 %0.0 Out.0 A2(0,0)\n"
            S2_ODD(6, 7)  "dpas.s8.s8.8.1 (M1_NM, 16) %0.0 %0.0 Out.512 A3(0,0)\n"
            "}\n" : "=rw"(ia) : "rw"(table), "rw"(packed), "rw"(aq[0]), "rw"(aq[1]), "rw"(aq[2]), "rw"(aq[3]));
#else
#pragma unroll
    for (int c = 0; c < 4; ++c)
        ia = INT2_MAD(aq[c], (int2)(w[2 * c], w[2 * c + 1]), ia);
#endif
    const fa_t fi = CVT_F(ia);
#pragma unroll
    for (int r = 0; r < SGM; ++r) EL(acc, r) += EL(fi, r) * (sb * inv[r]);
    return acc;
}

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_INT2_INT8_GEMV)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void int2_int8_gemv(const __global dt *A, const __global char *Aq,
        const __global dt *SA, const __global uint *B,
        const __global sbt *SB, __global ct *C, EPI_ARGS, int M, int N, int K) {
    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int sgn = sg % NSG_N;
    const int sgk = sg / NSG_N;
    const int n0 = (get_group_id(0) * NSG_N + sgn) * 16;
    const int m0 = get_group_id(1) * SGM;

    const int nsteps = K / GS;
    const int per = (nsteps + LS - 1) / LS;
    const int s_begin = sgk * per;
    const int s_end = min(nsteps, s_begin + per);

    fa_t acc = 0.0f;
    if (n0 < N) {
        int s = s_begin;
        for (; s + U <= s_end; s += U) {
            uint w[U][8];
            float sb[U];
            a_t aq[U][4];
            float inv[U][SGM];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)B, N * 4,
                        K / 16, N * 4, (int2)(n0, (s + u) * 8), w[u]);
                sb[u] = SB_ROW(s + u);
                load_a(A, Aq, SA, M, K, m0, s + u, aq[u], inv[u]);
            }
#pragma unroll
            for (int u = 0; u < U; ++u) acc = step(acc, w[u], sb[u], aq[u], inv[u]);
        }
#if U > 1
        for (; s < s_end; ++s) {
            uint w[8];
            a_t aq[4];
            float inv[SGM];
            intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)B, N * 4,
                    K / 16, N * 4, (int2)(n0, s * 8), w);
            const float sb = SB_ROW(s);
            load_a(A, Aq, SA, M, K, m0, s, aq, inv);
            acc = step(acc, w, sb, aq, inv);
        }
#endif
    }

#if LS > 1
    __local float red[(LS - 1) * NSG_N * SGM * 16];
    if (sgk > 0) {
        __local float *dst = red + (((sgk - 1) * NSG_N + sgn) * SGM) * 16;
        for (int r = 0; r < SGM; ++r) dst[r * 16 + lane] = EL(acc, r);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgk > 0) return;
    for (int j = 0; j < LS - 1; ++j) {
        const __local float *src = red + ((j * NSG_N + sgn) * SGM) * 16;
        for (int r = 0; r < SGM; ++r) EL(acc, r) += src[r * 16 + lane];
    }
#endif

    if (n0 >= N) return;
    for (int r = 0; r < SGM; ++r)
        if (m0 + r < M) {
            const size_t i = (size_t)(m0 + r) * N + n0 + lane;
            C[i] = CT_STORE(epi(EL(acc, r), epi_in(Other, Bias, i, n0 + lane)));
        }
}
#endif

// ---------------------------------------------------------------------------
// Large-M GEMM. A sub-group computes an MT_M x MT_N tile (MT_M % 8 == 0,
// MT_N % 16 == 0); a work-group is WG_M x WG_N sub-groups. Per 128-group:
// B (8 words per 16-column block) and SB are loaded once and reused for all
// MT_M/8 row blocks; each 8 x 128 A block is loaded (and for QMODE 1
// quantized) once and reused for all MT_N/16 column blocks. 2D block I/O
// zero-fills out-of-range reads and clips writes, so any M works.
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
#define WG_N 2
#endif
#define MB (MT_M / 8)
#define NB (MT_N / 16)
#if defined(INT2_UNSCALED) && !defined(INT2_PAIR_K) && !defined(INT2_PREPACK)
#error Use INT2_PAIR_K or prepacked weights for the unscaled control
#endif

#if defined(INT2_PAIR_K) && (!defined(INT2_VIA_SHFL) || defined(INT2_PANEL) || defined(INT2_SLM))
#error INT2_PAIR_K requires register LUT expansion
#endif
#if defined(INT2_SLM) && !defined(INT2_VIA_SHFL) && !defined(INT2_VIA_S8)
#error INT2_SLM requires INT2_VIA_SHFL or INT2_VIA_S8
#endif
#if defined(INT2_VIA_SHFL) || defined(INT2_VIA_S8)
#if defined(INT2_SLM) && (defined(INT2_PANEL) || (NB * 4) % WG_M != 0)
#error INT2_SLM requires an integral number of chunks per M subgroup and no INT2_PANEL
#endif
#if NB > 2 || defined(INT2_PANEL) || defined(INT2_SLM) || defined(INT2_STREAM_ROWS) || defined(INT2_PAIR_K)
#define INT2_STREAM_B
inline void stream_s2_tile(
#ifdef INT2_SLM
    const __local uint *shared,
#elif defined(INT2_PANEL)
    const __global uint *panel, int width, int height, int panel_n, int step_index,
#else
    const uint words[NB][8],
#endif
    const short8 activation[MB][4], const float8 inverse[MB],
    const float scales[NB], float8 accum[MB][NB]) {
#pragma unroll
    for (int column = 0; column < NB; ++column) {
#ifdef INT2_FP8_DPAS
    float8 dot[MB];
#else
    int8 dot[MB];
#endif
#pragma unroll
    for (int row = 0; row < MB; ++row)
#ifdef INT2_UNSCALED
        dot[row] = as_int8(accum[row][column]);
#else
        dot[row] = 0;
#endif
#if defined(INT2_LONG_K) && (defined(INT2_PAIR_K) || defined(INT2_PREPACK))
#ifdef INT2_PREPACK
    uint data[4][8];
#pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk)
        intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)panel, width * 4,
                height, width * 4, (int2)(panel_n + 16 * column, step_index * 32 + chunk * 8), data[chunk]);
    const int16 first = as_int16((uint16)(vload8(0, data[0]), vload8(0, data[1])));
    const int16 second = as_int16((uint16)(vload8(0, data[2]), vload8(0, data[3])));
#else
    const int16 first = lookup_two_chunks(s2_table(), vload4(0, words[column]));
    const int16 second = lookup_two_chunks(s2_table(), vload4(1, words[column]));
#endif
#pragma unroll
    for (int row = 0; row < MB; ++row) {
    #ifdef INT2_FP8_DPAS
        float8 partial;
        __asm__("{\n"
            ".decl Lo v_type=G type=ud num_elts=256 align=GRF alias=<%1,0>\n"
            ".decl Hi v_type=G type=ud num_elts=256 align=GRF alias=<%2,0>\n"
            ".decl Row0 v_type=G type=ud num_elts=64 align=GRF alias=<%3,0>\n"
            ".decl Row1 v_type=G type=ud num_elts=64 align=GRF alias=<%4,0>\n"
            ".decl Row2 v_type=G type=ud num_elts=64 align=GRF alias=<%5,0>\n"
            ".decl Row3 v_type=G type=ud num_elts=64 align=GRF alias=<%6,0>\n"
            "dpas.hf8.hf8.8.8 (M1_NM, 16) %0.0 %%null.0 Lo.0 Row0(0,0)\n"
            "dpas.hf8.hf8.8.8 (M1_NM, 16) %0.0 %0.0 Lo.512 Row1(0,0)\n"
            "dpas.hf8.hf8.8.8 (M1_NM, 16) %0.0 %0.0 Hi.0 Row2(0,0)\n"
            "dpas.hf8.hf8.8.8 (M1_NM, 16) %0.0 %0.0 Hi.512 Row3(0,0)\n}\n"
            : "=rw"(partial) : "rw"(first), "rw"(second), "rw"(activation[row][0]), "rw"(activation[row][1]),
              "rw"(activation[row][2]), "rw"(activation[row][3]));
        dot[row] = partial;
    #else
        dot[row] = intel_sub_group_i8_i8_matrix_mad_k32(activation[row][0], first.lo, dot[row]);
        dot[row] = intel_sub_group_i8_i8_matrix_mad_k32(activation[row][1], first.hi, dot[row]);
        dot[row] = intel_sub_group_i8_i8_matrix_mad_k32(activation[row][2], second.lo, dot[row]);
        dot[row] = intel_sub_group_i8_i8_matrix_mad_k32(activation[row][3], second.hi, dot[row]);
    #endif
    }
#elif defined(INT2_PAIR_K)
#pragma unroll
    for (int pair = 0; pair < 2; ++pair) {
        const int16 operands = lookup_two_chunks(s2_table(), vload4(pair, words[column]));
#pragma unroll
        for (int row = 0; row < MB; ++row)
            dot[row] = intel_sub_group_i8_i8_matrix_mad_k32(activation[row][2 * pair], operands.lo, dot[row]);
#pragma unroll
        for (int row = 0; row < MB; ++row)
            dot[row] = intel_sub_group_i8_i8_matrix_mad_k32(activation[row][2 * pair + 1], operands.hi, dot[row]);
    }
#else
#pragma unroll
    for (int chunk = 0; chunk < 4; ++chunk) {
    #ifdef INT2_SLM
        int8 operand;
    #pragma unroll
        for (int word = 0; word < 8; ++word)
            operand[word] = shared[((column * 4 + chunk) * 8 + word) * 16 + get_sub_group_local_id()];
    #elif defined(INT2_PANEL)
        uint data[8];
        intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)panel, width * 4,
            height, width * 4, (int2)(panel_n + 16 * column, step_index * 32 + chunk * 8), data);
        const int8 operand = as_int8(vload8(0, data));
    #else
        const int8 operand = expand_s2((int2)(words[column][2 * chunk], words[column][2 * chunk + 1]));
    #endif
#pragma unroll
        for (int row = 0; row < MB; ++row)
        dot[row] = intel_sub_group_i8_i8_matrix_mad_k32(activation[row][chunk], operand, dot[row]);
    }
#endif
#pragma unroll
    for (int row = 0; row < MB; ++row)
#ifdef INT2_UNSCALED
        accum[row][column] = as_float8(dot[row]);
#else
        accum[row][column] += convert_float8(dot[row]) * (scales[column] * inverse[row]);
#endif
    }
}
#else
inline void expand_s2_tile(const uint words[NB][8], int8 expanded[NB][4]) {
#pragma unroll
    for (int column = 0; column < NB; ++column)
#pragma unroll
        for (int chunk = 0; chunk < 4; ++chunk)
            expanded[column][chunk] = expand_s2((int2)(words[column][2 * chunk], words[column][2 * chunk + 1]));
}
#endif
#endif

// lane l gets SA[s, m + l] with one 2D read (pad columns past M are junk)
inline float load_sa(const __global dt *SA, int M, int K, int m, int s) {
    ushort t;
    intel_sub_group_2d_block_read_16b_1r16x1c((__global void *)SA, LDSA(M) * 2,
            K / GS, LDSA(M) * 2, (int2)(m, s), &t);
    return TOF(t);
}

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_INT2_INT8_GEMM_MT)
#ifdef INT2_PANEL
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void expand_panel(const __global uint *packed, __global uint *panel,
        int N, int offset, int width) {
    const int column = get_global_id(0);
    const int chunk = get_global_id(1);
#ifdef INT2_PLAIN_I8
    if (column >= N / 4) return;
    const uint4 codes = vload4(column, packed + (size_t)chunk * N);
#pragma unroll
    for (int index = 0; index < 16; ++index) {
        const uint4 values = (codes >> (2 * index)) & 3u;
        const uchar4 bytes = convert_uchar4((values ^ 2u) - 2u);
        panel[(size_t)(16 * chunk + index) * (N / 4) + column] = as_uint(bytes);
    }
#else
    const int column_global = offset + column;
    int2 codes = 0;
    if (column_global < N) {
        codes.s0 = packed[(size_t)(2 * chunk) * N + column_global];
        codes.s1 = packed[(size_t)(2 * chunk + 1) * N + column_global];
    }
    const int8 expanded = expand_s2(codes);
#pragma unroll
    for (int word = 0; word < 8; ++word)
        panel[(size_t)(8 * chunk + word) * width + column] = expanded[word];
#endif
}
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void int2_int8_gemm_mt(const __global dt *A, const __global char *Aq,
        const __global dt *SA, const __global uint *B,
        const __global sbt *SB, __global ct *C, EPI_ARGS, int M, int N, int K
#ifdef INT2_PANEL
        , int offset, int width
#endif
        ) {
    const int sg = get_sub_group_id();
#if defined(INT2_PLAIN_I8) || defined(INT2_M_FIRST)
    const int m0 = (get_group_id(0) * WG_M + sg / WG_N) * MT_M;
    const int panel_n = (get_group_id(1) * WG_N + sg % WG_N) * MT_N;
#else
    const int m0 = (get_group_id(1) * WG_M + sg / WG_N) * MT_M;
    const int panel_n = (get_group_id(0) * WG_N + sg % WG_N) * MT_N;
#endif
#ifdef INT2_PANEL
    const int n0 = offset + panel_n;
#else
    const int n0 = panel_n;
#endif
#if defined(INT2_PAIR_K) || defined(INT2_PREPACK)
    if (m0 >= M || n0 >= N) return;
#endif

    float8 acc[MB][NB];
    #ifdef INT2_PLAIN_I8
    #if defined(INT2_WIDE) && (NB != 4 || (MB != 4 && MB != 5))
    #error INT2_WIDE requires a 32x64 or 40x64 tile
    #endif
        int8 dots[MB][NB] = {0};
        for (int step_index = 0; step_index < K / 32; ++step_index) {
        #if PF > 0
            if (step_index + PF < K / 32)
                for (int column = 0; column < NB; ++column)
                intel_sub_group_2d_block_prefetch_8b_32r16x1c((__global void *)B, N, K, N,
                    (int2)(n0 + column * 16, (step_index + PF) * 32));
        #endif
        #if PFA > 0
            if (step_index + PFA < K / 32)
                for (int row = 0; row < MB; ++row)
                intel_sub_group_2d_block_prefetch_16b_8r16x1c((__global void *)Aq, K, M, K,
                    (int2)((step_index + PFA) * 16, m0 + row * 8));
        #endif
        short8 activations[MB];
        #ifdef INT2_WIDE
            uint weights[32];
            intel_sub_group_2d_block_read_transform_8b_32r16x4c((__global void *)B, N, K, N,
                (int2)(n0, step_index * 32), weights);
            ushort rows[32];
            intel_sub_group_2d_block_read_16b_32r16x1c((__global void *)Aq, K, M, K,
                (int2)(step_index * 16, m0), rows);
            for (int row = 0; row < 4; ++row) activations[row] = as_short8(vload8(row, rows));
        #if MB == 5
            ushort tail[8];
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)Aq, K, M, K,
                (int2)(step_index * 16, m0 + 32), tail);
            activations[4] = as_short8(vload8(0, tail));
        #endif
        #else
    #pragma unroll
        for (int row = 0; row < MB; ++row) {
            ushort data[8];
            intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)Aq, K, M, K,
                (int2)(step_index * 16, m0 + row * 8), data);
            activations[row] = as_short8(vload8(0, data));
        }
#endif
    #pragma unroll
        for (int column = 0; column < NB; ++column) {
#ifdef INT2_WIDE
            const int8 operand = as_int8(vload8(column, weights));
#else
            uint words[8];
            intel_sub_group_2d_block_read_transform_8b_32r16x1c((__global void *)B, N, K, N,
                (int2)(n0 + column * 16, step_index * 32), words);
            const int8 operand = as_int8(vload8(0, words));
#endif
    #pragma unroll
            for (int row = 0; row < MB; ++row)
            dots[row][column] = intel_sub_group_i8_i8_matrix_mad_k32(activations[row], operand, dots[row][column]);
        }
        }
        for (int row = 0; row < MB; ++row)
        for (int column = 0; column < NB; ++column) acc[row][column] = convert_float8(dots[row][column]);
    #else
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) acc[i][j] = 0.0f;

    // The int32 -> fp32 rescale makes this loop ALU-bound, so the scale path is kept minimal: one 2D read per
    // step (prefetching the next row, 2D or 1D, measured slower), and for E4M3 the x 2^8 of the conversion
    // folded into the per-row 1 / SA (fp16 4.37 / E4M3 4.81 ms before the fold, M=1024 17408x5120)
#ifdef FP8S
#define SB_ROWS ((K / GS + 1) / 2)
#define SB_Y(s) ((s) / 2)
#ifdef INT2_FP8_SCALE_CVT
#define SB_CVT(t, s) fp8_scale(t, s)
#define INV_FOLD 1.0f
#else
#define SB_CVT(t, s) e4m3_to_float_div256(((uint)(t) >> (8 * ((s) & 1))) & 0xffu)
#define INV_FOLD 256.0f
#endif
#else
#define SB_ROWS (K / GS)
#define SB_Y(s) (s)
#define SB_CVT(t, s) TOF(t)
#define INV_FOLD 1.0f
#endif
#define LOAD_SB(t, s) \
    for (int j = 0; j < NB; j += 2) { \
        if (j + 1 < NB) \
            intel_sub_group_2d_block_read_16b_1r16x2c((__global void *)SB, N * 2, SB_ROWS, N * 2, \
                    (int2)(n0 + 16 * j, SB_Y(s)), &t[j]); \
        else \
            intel_sub_group_2d_block_read_16b_1r16x1c((__global void *)SB, N * 2, SB_ROWS, N * 2, \
                    (int2)(n0 + 16 * j, SB_Y(s)), &t[j]); \
    }

#ifdef INT2_SLM
    __local uint buffers[2][WG_N][NB * 4 * 8 * 16];
#endif
#ifdef INT2_PIPE_SCALE
#if !defined(INT2_PAIR_K) || QMODE != 0
#error INT2_PIPE_SCALE requires paired LUT and QMODE 0
#endif
    ushort next_sb[NB];
    LOAD_SB(next_sb, 0)
#ifndef INT2_FP8_DPAS
    float next_sa[(MB + 1) / 2];
#pragma unroll
    for (int block = 0; block < (MB + 1) / 2; ++block)
        next_sa[block] = load_sa(SA, M, K, m0 + 16 * block, 0);
    #endif
#endif
    for (int s = 0; s < K / GS; ++s) {
        float sb[NB];
#ifdef INT2_PIPE_SCALE
#ifndef INT2_FP8_DPAS
        float inverses[(MB + 1) / 2];
#pragma unroll
        for (int block = 0; block < (MB + 1) / 2; ++block) {
            inverses[block] = native_recip(next_sa[block]) * INV_FOLD;
            next_sa[block] = load_sa(SA, M, K, m0 + 16 * block, s + 1);
        }
#endif
        for (int column = 0; column < NB; ++column) sb[column] = SB_CVT(next_sb[column], s);
        LOAD_SB(next_sb, (s + 1))
#endif
#if PF > 0 && defined(INT2_PREPACK)
        if (s + PF < K / GS)
            for (int column = 0; column < NB; ++column)
                for (int chunk = 0; chunk < 4; ++chunk)
                    intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)B, N * 4,
                            K / 4, N * 4, (int2)(n0 + 16 * column, (s + PF) * 32 + chunk * 8));
#endif
#if PF > 0 && defined(INT2_PAIR_K)
#ifdef INT2_COOP_PF
    if (sg / WG_N == 0)
#endif
        if (s + PF < K / GS)
            for (int column = 0; column < NB; ++column)
                intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void *)B, N * 4,
                        K / 16, N * 4, (int2)(n0 + 16 * column, (s + PF) * 8));
#endif
#if PFA > 0 && defined(INT2_PAIR_K) && QMODE == 0
        if (s + PFA < K / GS)
            for (int row = 0; row < MB; ++row)
                for (int part = 0; part < 2; ++part)
                    intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void *)Aq, K, M, K,
                            (int2)((s + PFA) * GS / 2 + 32 * part, m0 + 8 * row));
#endif
#ifdef INT2_SLM
        __local uint *shared = buffers[s & 1][sg % WG_N];
        const int lane = get_sub_group_local_id();
#pragma unroll
        for (int part = 0; part < NB * 4 / WG_M; ++part) {
            const int block = part * WG_M + sg / WG_N;
            const int column = n0 + (block / 4) * 16 + lane;
            const size_t base = (size_t)(s * 8 + (block % 4) * 2) * N + column;
            int2 codes = 0;
            if (column < N) codes = (int2)(B[base], B[base + N]);
            const int8 expanded = expand_s2(codes);
#pragma unroll
            for (int word = 0; word < 8; ++word)
                shared[(block * 8 + word) * 16 + lane] = expanded[word];
        }
#elif !defined(INT2_PANEL)
        uint w[NB][8];
        for (int j = 0; j < NB; ++j)
            intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)B, N * 4,
                    K / 16, N * 4, (int2)(n0 + 16 * j, s * 8), w[j]);
#endif
#ifndef INT2_PIPE_SCALE
        {
            ushort t[NB];
            LOAD_SB(t, s)
            for (int j = 0; j < NB; ++j) sb[j] = SB_CVT(t[j], s);
        }
#endif
    #ifdef INT2_STREAM_B
        short8 activation[MB][4];
        float8 inverse[MB];
    #elif defined(INT2_VIA_SHFL) || defined(INT2_VIA_S8)
        int8 expanded[NB][4];
        expand_s2_tile(w, expanded);
    #endif
    #if (defined(INT2_PAIR_K) || defined(INT2_PREPACK)) && QMODE == 0
        float inverse_pair;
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
#ifdef INT2_FP8_DPAS
            for (int r = 0; r < 8; ++r) inv[r] = INV_FOLD;
#elif defined(INT2_PAIR_K) || defined(INT2_PREPACK)
#ifdef INT2_PIPE_SCALE
            inverse_pair = inverses[i / 2];
#else
            if (!(i & 1)) inverse_pair = native_recip(load_sa(SA, M, K, mr, s)) * INV_FOLD;
#endif
            for (int r = 0; r < 8; ++r) inv[r] = sub_group_broadcast(inverse_pair, (i & 1) * 8 + r);
#else
            const float sal = load_sa(SA, M, K, mr, s);
            // rows >= M get inf here, but their int32 dot is 0 and the store clips them
            const float invl = native_recip(sal) * INV_FOLD;
            for (int r = 0; r < 8; ++r) inv[r] = sub_group_broadcast(invl, r);
#endif
#else
            uint a[4][8];
            for (int c = 0; c < 4; ++c)
                intel_sub_group_2d_block_read_32b_8r16x1c((__global void *)A, K * 2, M,
                        K * 2, (int2)(s * GS / 2 + 16 * c, mr), a[c]);
            const float sal = load_sa(SA, M, K, mr, s);
            for (int c = 0; c < 4; ++c) aq[c] = quant8x32(vload8(0, a[c]), sal);
            const float invl = native_recip(sal) * INV_FOLD;
            for (int r = 0; r < 8; ++r) inv[r] = sub_group_broadcast(invl, r);
#endif
#ifdef INT2_STREAM_B
            for (int chunk = 0; chunk < 4; ++chunk) activation[i][chunk] = aq[chunk];
            inverse[i] = vload8(0, inv);
#else
            // the NB column-block chains interleaved explicitly (c outer): IGC otherwise may issue each
            // 4-deep chain back to back (FP8S build: 4.6 vs 3.7 ms)
            int8 ia[NB];
            for (int j = 0; j < NB; ++j) ia[j] = 0;
            for (int c = 0; c < 4; ++c)
                for (int j = 0; j < NB; ++j)
#if defined(INT2_VIA_SHFL) || defined(INT2_VIA_S8)
                    ia[j] = intel_sub_group_i8_i8_matrix_mad_k32(aq[c], expanded[j][c], ia[j]);
#else
                    ia[j] = INT2_MAD(aq[c], (int2)(w[j][2 * c], w[j][2 * c + 1]), ia[j]);
#endif
            for (int j = 0; j < NB; ++j) {
                const float8 fi = convert_float8(ia[j]);
                for (int r = 0; r < 8; ++r) acc[i][j][r] += fi[r] * (sb[j] * inv[r]);
            }
#endif
        }
#ifdef INT2_SLM
    barrier(CLK_LOCAL_MEM_FENCE);
    stream_s2_tile(shared, activation, inverse, sb, acc);
#elif defined(INT2_PANEL)
    stream_s2_tile(B, width, K / 4, panel_n, s, activation, inverse, sb, acc);
#elif defined(INT2_STREAM_B)
        stream_s2_tile(w, activation, inverse, sb, acc);
#endif
    }

#endif
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) {
#ifdef INT2_UNSCALED
            acc[i][j] = convert_float8(as_int8(acc[i][j]));
#endif
            epi_store8x16(C, Other, Bias, M, N, m0 + 8 * i, n0 + 16 * j, acc[i][j]);
        }
}
#endif
