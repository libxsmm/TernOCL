// int2 weights x E4M3 (FP8) scales GEMV for Xe3, fp16 activations and DPAS:
//
//   C[m,n] = fp16( epi( sum_k A[m,k] * code(k,n) * S[k/128, n] ) )
//
//   A : fp16 [M, K] row-major
//   B : ushort [K/8, N], the int2 codes repacked as sign / nonzero bit planes (see dq_fp8)
//   S : E4M3 [K/128, N]
//   C : fp16, or fp32 with -DOUT_F32, [M, N]
//
// Codes are {0, +1, -1}. Each DPAS B register is built in the FP8 domain, two
// registers per SIMD32 instruction ((S ^ sign) & zero mask on 2 x 16 bits),
// then converted by the native hf8 -> hf mov (vISA fcvt, float pipe).
// Same work split and knobs as int2_fp16_upcvt_gemm: SGM rows per sub-group,
// NSG_N sub-groups along N, LS sub-groups splitting K, U k-steps of loads issued
// before compute. Requires N % 16 == 0, N >= 32 and K % 128 == 0.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#define MAD intel_sub_group_f16_f16_matrix_mad_k16
#define TOF(h) convert_float(as_half(h))
#define TOF8(h8) convert_float8(as_half8(h8))
#define TO_DT(x) as_ushort(convert_half(x))
#define TO_DT8(x) as_ushort8(convert_half8(x))
typedef ushort dt;

#include "epilogue.clh"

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

// one 2-row 2D read per k16 block, so the first DPAS waits for 64 B only
inline void load_b(const __global ushort *B, int N, int K, int n0, int s, __private ushort2 *w) {
    for (int c = 0; c < 8; ++c)
        intel_sub_group_2d_block_read_16b_2r16x1c((__global void *)B, N * 2, K / 8, N * 2,
                (int2)(n0, (s * 8 + c) * 2), (__private ushort *)&w[c]);
}

inline uint load_sf(const __global uchar *S, int N, int n0, int s) {
    const uint p = intel_sub_group_block_read_uc(S + (size_t)s * N + n0) * 0x0101u;
    const uint l = get_sub_group_local_id();
    return sub_group_shuffle(p, (2 * l) & 15) | (sub_group_shuffle(p, (2 * l + 1) & 15) << 16);
}

inline acc_t step(acc_t acc, const __private ushort2 *w, uint sf, const __private ushort8 *ar) {
#pragma unroll
    for (int c = 0; c < 8; ++c) {
        a_t a;
#if SGM == 1
        a = as_short(ar[0][c]);
#else
        for (int r = 0; r < SGM; ++r) a[r] = as_short(ar[r][c]);
#endif
        acc = MAD(a, dq_fp8(w[c], sf), acc);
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
