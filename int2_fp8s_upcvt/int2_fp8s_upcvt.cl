// int2 weights x E4M3 (FP8) scales GEMV and large-M GEMM for Xe3, fp16 activations and DPAS:
//
//   C[m,n] = fp16( epi( sum_k A[m,k] * code(k,n) * S[k/128, n] ) )
//
//   A : fp16 [M, K] row-major
//   B : ushort [K/8, N], the int2 codes repacked as sign / nonzero bit planes (see dq_fp8)
//   S : E4M3, step pairs [ceil(K/256), N, 2]: scale (k/128, n) at byte (k/256 * N + n) * 2 + k/128 % 2
//   C : fp16, or fp32 with -DOUT_F32, [M, N]
//
// Codes are {0, +1, -1}. Each DPAS B register is built in the FP8 domain, two
// registers per SIMD32 instruction ((S ^ sign) & zero mask on 2 x 16 bits),
// then converted by the native hf8 -> hf mov (vISA fcvt, float pipe).
// Same work split and knobs as int2_fp16_upcvt_gemm: SGM rows per sub-group,
// NSG_N sub-groups along N, LS sub-groups splitting K, U k-steps of loads issued
// before compute. int2_fp8s_upcvt_gemm_mt (prefill) tiles as int2_fp16_upcvt_gemm_mt.
// Requires N % 16 == 0, N >= 32 and K % 128 == 0.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define MAD intel_sub_group_f16_f16_matrix_mad_k16
#define TOF(h) convert_float(as_half(h))
#define TOF8(h8) convert_float8(as_half8(h8))
#define TO_DT(x) as_ushort(convert_half(x))
#define TO_DT8(x) as_ushort8(convert_half8(x))
typedef ushort dt;

#include "epilogue.clh"
#include "e4m3.clh"

#ifndef SGM
#define SGM 1
#endif
#ifndef NSG_N
#define NSG_N 2
#endif
#ifndef LS
#define LS 4
#endif
#ifndef U
#define U 2
#endif
#define SG_N 16
#define GS 128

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

// One k16 block: w = 2 rows x 16 columns of ushort (uw element i < 16: column i, registers
// 0..3; 16 + i: column i, registers 4..7). In a half, register c = 4h + cc keeps
//   sign(row 2c + j) at bit 8j + 7 - 2cc, nonzero(row 2c + j) at bit (16 + 8j - 2cc) % 16,
// so rol by 2cc puts the signs at 7 / 15 and the nonzero bits at 0 / 8 for both halves.
// sf: uw element i = (s | s << 8) of column i % 16.
#define F8_DECL(c) ".decl ZX" #c " v_type=G type=uw num_elts=32 align=GRF\n" \
    ".decl ZS" #c " v_type=G type=uw num_elts=32 align=GRF\n" \
    ".decl ZN" #c " v_type=G type=uw num_elts=32 align=GRF\n" \
    ".decl ZF" #c " v_type=G type=uw num_elts=32 align=GRF\n" \
    ".decl ZFB" #c " v_type=G type=b num_elts=64 align=GRF alias=<ZF" #c ",0>\n" \
    ".decl ZH" #c " v_type=G type=b num_elts=32 align=GRF\n"
#define F8_ROL(c, n) "rol (M1_NM, 32) ZX" #c "(0,0)<1> WV(0,0)<1;1,0> " #n ":uw\n"
#define F8_SG(c, x) "and (M1_NM, 32) ZS" #c "(0,0)<1> " x "(0,0)<1;1,0> 0x8080:uw\n"
#define F8_NZ(c, x) "and (M1_NM, 32) ZN" #c "(0,0)<1> " x "(0,0)<1;1,0> 0x0101:uw\n"
#define F8_MK(c) "mul (M1_NM, 32) ZN" #c "(0,0)<1> ZN" #c "(0,0)<1;1,0> 0xff:uw\n"
#define F8_BFN(c) "bfn.x60 (M1_NM, 32) ZF" #c "(0,0)<1> SF(0,0)<1;1,0> ZS" #c "(0,0)<1;1,0> ZN" #c "(0,0)<1;1,0>\n"
// hf8 -> hf reads only from GRF offset 0: the high 32 bytes take one byte copy
#define F8_CVT(c, c4) "fcvt (M1_NM, 32) BH(" #c ",0)<1> ZFB" #c "(0,0)<1;1,0>\n" \
    "mov (M1_NM, 32) ZH" #c "(0,0)<1> ZFB" #c "(0,32)<1;1,0>\n" \
    "fcvt (M1_NM, 32) BH(" #c4 ",0)<1> ZH" #c "(0,0)<1;1,0>\n"

inline int8 dq_fp8(ushort2 w, uint sf) {
    int8 r;
    __asm__("{\n"
        ".decl WV v_type=G type=uw num_elts=32 align=GRF alias=<%1,0>\n"
        ".decl SF v_type=G type=uw num_elts=32 align=GRF alias=<%2,0>\n"
        ".decl BH v_type=G type=hf num_elts=256 align=GRF alias=<%0,0>\n"
        F8_DECL(0) F8_DECL(1) F8_DECL(2) F8_DECL(3)
        F8_ROL(1, 2) F8_ROL(2, 4) F8_ROL(3, 6)
        F8_SG(0, "WV") F8_SG(1, "ZX1") F8_SG(2, "ZX2") F8_SG(3, "ZX3")
        F8_NZ(0, "WV") F8_NZ(1, "ZX1") F8_NZ(2, "ZX2") F8_NZ(3, "ZX3")
        F8_MK(0) F8_MK(1) F8_MK(2) F8_MK(3)
        F8_BFN(0) F8_BFN(1) F8_BFN(2) F8_BFN(3)
        F8_CVT(0, 4) F8_CVT(1, 5) F8_CVT(2, 6) F8_CVT(3, 7)
        "}\n" : "=rw"(r) : "rw"(w), "rw"(sf));
    return r;
}

// The compute-bound GEMM builds the B registers as int2_fp16_upcvt's dq_word (and.nz flags, two sels per
// register, fp16 scale pairs) on the repacked planes: the ushort2 w = (plane 0, plane 1) of a K16 block is
// component-major (16 lanes of plane h at uw 16h, read in place by <1;2,0>), plane h holds register
// c = 4h + cc, so only the bit masks differ (sign 8j + 7 - 2cc, nonzero (16 + 8j - 2cc) % 16).
#define I2_ROW(c, h, mz, ms) \
    "and (M1_NM, 32) T(0,0)<1> WH(0," #h ")<1;2,0> MK(0," #mz ")<0;2,1>\n" \
    "cmp.ne (M1_NM, 32) PZ" #c " T(0,0)<1;1,0> 0x0:uw\n" \
    "and (M1_NM, 32) T(0,0)<1> WH(0," #h ")<1;2,0> MK(0," #ms ")<0;2,1>\n" \
    "cmp.ne (M1_NM, 32) PS" #c " T(0,0)<1;1,0> 0x0:uw\n" \
    "(PS" #c ") sel (M1_NM, 32) BW(" #c ",0)<1> NW(0,0)<1;1,0> PW(0,0)<1;1,0>\n" \
    "(PZ" #c ") sel (M1_NM, 32) BW(" #c ",0)<1> BW(" #c ",0)<1;1,0> 0x0:uw\n"
#define I2_PDECL(c) ".decl PZ" #c " v_type=P num_elts=32\n.decl PS" #c " v_type=P num_elts=32\n"

inline int8 dq_sel(ushort2 w, uint s2) {
    const uint n2 = s2 ^ 0x80008000u;
    // lane l < 8: cc = l & 3; l < 4 nonzero, else sign masks of rows 2c (low uw) and 2c + 1 (high uw)
    const uint l = get_sub_group_local_id() & 7, cc = l & 3;
    const uint mk = l < 4 ? (1u << ((16 - 2 * cc) & 15)) | (1u << (8 - 2 * cc)) << 16
                          : (1u << (7 - 2 * cc)) | (1u << (15 - 2 * cc)) << 16;
    int8 r;
    __asm__("{\n"
        ".decl WH v_type=G type=uw num_elts=32 align=GRF alias=<%1,0>\n"
        ".decl PW v_type=G type=uw num_elts=32 align=GRF alias=<%2,0>\n"
        ".decl NW v_type=G type=uw num_elts=32 align=GRF alias=<%3,0>\n"
        ".decl MK v_type=G type=uw num_elts=32 align=GRF alias=<%4,0>\n"
        ".decl BW v_type=G type=uw num_elts=256 align=GRF alias=<%0,0>\n"
        ".decl T v_type=G type=uw num_elts=32 align=GRF\n"
        I2_PDECL(0) I2_PDECL(1) I2_PDECL(2) I2_PDECL(3)
        I2_PDECL(4) I2_PDECL(5) I2_PDECL(6) I2_PDECL(7)
        I2_ROW(0, 0, 0, 8) I2_ROW(1, 0, 2, 10) I2_ROW(2, 0, 4, 12) I2_ROW(3, 0, 6, 14)
        I2_ROW(4, 16, 0, 8) I2_ROW(5, 16, 2, 10) I2_ROW(6, 16, 4, 12) I2_ROW(7, 16, 6, 14)
        "}\n" : "=rw"(r) : "rw"(w), "rw"(s2), "rw"(n2), "rw"(mk));
    return r;
}

// one 2-row 2D read per k16 block, so the first DPAS waits for 64 B only
inline void load_b(const __global ushort *B, int N, int K, int n0, int s, __private ushort2 *w) {
    for (int c = 0; c < 8; ++c)
        intel_sub_group_2d_block_read_16b_2r16x1c((__global void *)B, N * 2, K / 8, N * 2,
                (int2)(n0, (s * 8 + c) * 2), (__private ushort *)&w[c]);
}

#ifdef GEMV_SEL
// select decode on fp16 scale pairs (the E4M3 scale upconverted once per column and step)
inline uint load_sf(const __global uchar *S, int N, int n0, int s) {
    return (uint)e4m3_to_hbits(e4m3_byte(S, N, n0, s)) * 0x10001u;
}
#define DQ dq_sel
#else
#define DQ dq_fp8
inline uint load_sf(const __global uchar *S, int N, int n0, int s) {
    const uint pr = intel_sub_group_block_read_us((const __global ushort *)S + (size_t)(s / 2) * N + n0);
    const uint p = ((s & 1) ? pr >> 8 : pr & 0xffu) * 0x0101u;
    const uint l = get_sub_group_local_id();
    return sub_group_shuffle(p, (2 * l) & 15) | (sub_group_shuffle(p, (2 * l + 1) & 15) << 16);
}
#endif

inline acc_t step(acc_t acc, const __private ushort2 *w, uint sf, const __private ushort8 *ar) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        a_t a;
#if SGM == 1
        a = as_short(ar[0][c]);
#else
        for (int r = 0; r < SGM; ++r) a[r] = as_short(ar[r][c]);
#endif
        acc = MAD(a, DQ(w[c], sf), acc);
    }
    return acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(SG_N * NSG_N * LS, 1, 1)))
__kernel void int2_fp8s_upcvt_gemv(const __global dt *A, const __global ushort *B,
        const __global uchar *S, __global ct *C, EPI_ARGS, int M, int N, int K) {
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
            ushort2 w[U][8];
            uint sf[U];
            ushort8 ar[U][SGM];
#pragma unroll
            for (int u = 0; u < U; ++u) {
                load_b(B, N, K, n0, s + u, w[u]);
                sf[u] = load_sf(S, N, n0, s + u);
                for (int r = 0; r < SGM; ++r)
                    ar[u][r] = (SGM == 1 || m0 + r < M)
                            ? intel_sub_group_block_read_us8((const __global ushort *)(A
                                    + (size_t)(m0 + r) * K + (s + u) * GS))
                            : (ushort8)0;
            }
#pragma unroll
            for (int u = 0; u < U; ++u) acc = step(acc, w[u], sf[u], ar[u]);
        }
        for (; s < s_end; ++s) {
            ushort2 w[8];
            load_b(B, N, K, n0, s, w);
            const uint sf = load_sf(S, N, n0, s);
            ushort8 ar[SGM];
            for (int r = 0; r < SGM; ++r)
                ar[r] = (SGM == 1 || m0 + r < M)
                        ? intel_sub_group_block_read_us8((const __global ushort *)(A
                                + (size_t)(m0 + r) * K + s * GS))
                        : (ushort8)0;
            acc = step(acc, w, sf, ar);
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
            const float v = acc;
#else
            const float v = acc[r];
#endif
            C[i] = CT_STORE(epi(v, epi_in(Other, Bias, i, n0 + lane)));
        }
}

// ---------------------------------------------------------------------------
// Large-M GEMM on the same B / S as the GEMV. A sub-group computes MT_M x MT_N
// (MT_M % 8 == 0, MT_N % 16 == 0): per 128-K step one 16-row 2D read of B and one
// scale row per 16-column block, each K16 block dequantized once (dq_fp8) for all
// MT_M/8 DPAS row blocks. A work-group is WG_M x WG_N sub-groups; 2D block I/O
// zero-fills reads and clips writes outside the matrix, so any M works.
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
#define AR (MT_M % 32 == 0 ? 32 : (MT_M % 16 == 0 ? 16 : 8))
#if AR == 32
#define A_READ intel_sub_group_2d_block_read_16b_32r16x2c
#elif AR == 16
#define A_READ intel_sub_group_2d_block_read_16b_16r16x2c
#else
#define A_READ intel_sub_group_2d_block_read_16b_8r16x2c
#endif


__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void int2_fp8s_upcvt_gemm_mt(const __global dt *A, const __global ushort *B,
        const __global uchar *S, __global ct *C, EPI_ARGS, int M, int N, int K) {
    const int sg = get_sub_group_id();
    const int m0 = (get_group_id(1) * WG_M + sg / WG_N) * MT_M;
    const int n0 = (get_group_id(0) * WG_N + sg % WG_N) * MT_N;

    float8 acc[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) acc[i][j] = 0.0f;

    for (int s = 0; s < K / GS; ++s) {
        ushort w[NB][16];
        uint sf[NB];
        for (int j = 0; j < NB; ++j) {
            intel_sub_group_2d_block_read_16b_16r16x1c((__global void *)B, N * 2, K / 8, N * 2,
                    (int2)(n0 + 16 * j, s * 16), w[j]);
#ifdef GEMM_F8DQ
            sf[j] = n0 + 16 * j < N ? load_sf(S, N, n0 + 16 * j, s) : 0u;
#else
            sf[j] = (uint)e4m3_scale_h(S, N, K, n0 + 16 * j, s) * 0x10001u;
#endif
        }
        // one A read of AR rows x 32 K feeds two K16 blocks
#pragma unroll
        for (int c2 = 0; c2 < GS / 32; ++c2) {
            ushort a[MT_M / AR][2 * AR];
            for (int i = 0; i < MT_M / AR; ++i)
                A_READ((__global void *)A, K * 2, M, K * 2, (int2)(s * GS + 32 * c2, m0 + AR * i), a[i]);
#pragma unroll
            for (int h = 0; h < 2; ++h)
                for (int j = 0; j < NB; ++j) {
                    const int c = 2 * c2 + h;
#ifdef GEMM_F8DQ
                    const int8 b = dq_fp8((ushort2)(w[j][2 * c], w[j][2 * c + 1]), sf[j]);
#else
                    const int8 b = dq_sel((ushort2)(w[j][2 * c], w[j][2 * c + 1]), sf[j]);
#endif
                    for (int i = 0; i < MB; ++i)
                        acc[i][j] = MAD(as_short8(vload8(0,
                                &a[i / (AR / 8)][h * AR + 8 * (i % (AR / 8))])), b, acc[i][j]);
                }
        }
    }

    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) {
            float8 v = acc[i][j];
            __asm__ volatile("" : "+rw"(v));  // keeps the fp16 cast out of the K loop (spills)
            epi_store8x16(C, Other, Bias, M, N, m0 + 8 * i, n0 + 16 * j, v);
        }
}
