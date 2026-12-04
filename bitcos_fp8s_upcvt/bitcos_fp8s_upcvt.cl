// BITCOS ternary GEMV / GEMM with E4M3 (FP8) scales for Xe3, fp16 activations and DPAS:
//
//   C[m,n] = fp16( epi( sum_k A[m,k] * code(k,n) * S[k/128, n] ) ),  code in {-1, 0, +1}
//
//   A : fp16 [M, K] row-major, S : E4M3 step pairs [ceil(K/256), N, 2] (common/e4m3.clh), C : ct [M, N] (epilogue.clh)
//   B : the BITCOS buffer of bitcos_fp16_upcvt, unchanged (common/bitcos.hpp):
//       bitmap [K/32][N] | offsets [N] | signs (one bit per non-zero, 1 -> -1)
//   SR: slice_ranks [LS-1][N] (GEMV K slicing)
//
// Decode per lane (= column) and 32-row block, in the FP8 domain:
//   - 8 four-row groups; presence nibble m and the next four compact sign bits s index a
//     256-entry SLM table of 4-byte entries, one FP8 mask per row: 0x00 absent, 0x7f +1, 0xff -1
//     (half the SLM bytes of the fp16-code table), the sign window shifts by popcount(m);
//   - per DPAS register (rows 2c, 2c+1 of 16 columns): one SIMD16 :uw and both packs the lane's
//     row pair out of its 4-byte entry and applies the scale, (s | 0x80) & mask = 0 / +s / -s;
//   - the native hf8 -> hf convert (vISA fcvt from :b, float pipe) gives the fp16 B operand,
//     already scaled, so the DPAS accumulate straight into the result.
// Work split as bitcos_fp16_upcvt: GEMV SGM / NSG_N / LS (K slices enter the sign stream at
// SR), GEMM MT_M x MT_N sub-group tiles in WG_M x WG_N work-groups. SIGN_IL: interleaved signs.
// Requires N % 16 == 0 and K % (64 * LS) == 0 (GEMV), K % 128 == 0.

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
#define GS 128
#define STEP 64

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

// XeTLA's sign gather: L1 / L3 cached (a column's next steps re-read the words)
enum LSC_LDCC { LSC_LDCC_DEFAULT = 0, LSC_LDCC_L1UC_L3UC = 1, LSC_LDCC_L1UC_L3C = 2,
    LSC_LDCC_L1C_L3UC = 3, LSC_LDCC_L1C_L3C = 4 };
uint3 __builtin_IB_lsc_load_global_uint3(const __global uint3 *base, int imm_elem_off,
        enum LSC_LDCC cache);
#ifdef SIGN_IL
#define GATHER_SIGNS(o, w) (uint3)(signs[(o) + 16 * (w)], signs[(o) + 16 * (w) + 16], signs[(o) + 16 * (w) + 32])
#else
#define GATHER_SIGNS(o, w) __builtin_IB_lsc_load_global_uint3((const __global uint3 *)(signs + (o) + (w)), 0, LSC_LDCC_L1C_L3C)
#endif

// entry (m, s): byte i = FP8 mask of row i of the group (the sign of rank sum(m_j, j < i))
inline void build_lut(__local uint *lut) {
    for (int idx = get_local_id(0); idx < 256; idx += get_local_size(0)) {
        const uint m = (uint)idx >> 4, s = (uint)idx & 15u;
        uint v = 0, r = 0;
        for (int i = 0; i < 4; ++i) {
            const uint p = (m >> i) & 1u;
            v |= (p ? (((s >> r) & 1u) ? 0xffu : 0x7fu) : 0u) << (8 * i);
            r += p;
        }
        lut[(m << 4) | s] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Sign window at bit `rank` from the gathered words q (q.x = word w0; rank/32 - w0 is 0 or 1).
inline uint sign_window(uint3 q, uint w0, uint rank) {
    const uint m = (rank >> 5) - w0;
    const uint lo = m ? q.y : q.x, hi = m ? q.z : q.y;
    const uint sh = rank & 31u;
    return (lo >> sh) | ((hi << ((32u - sh) & 31u)) & (sh ? 0xffffffffu : 0u));
}

// Lookups g = 0..3 (lane dword: FP8 masks of rows 4g..4g+3) -> one k16 B operand. Register 2g takes
// the low uw of each lane (rows 4g, 4g+1), 2g+1 the high uw; hf8 -> hf reads from GRF offset 0.
#define CVT_REG(c, g, h) "and (M1_NM, 16) T(" #c ",0)<1> E(" #g "," #h ")<2;1,0> SW(0,0)<1;1,0>\n" \
    "fcvt (M1_NM, 32) BH(" #c ",0)<1> TB(" #c ",0)<1;1,0>\n"
inline int8 cvt4(uint4 e, ushort sw) {
    int8 b;
    __asm__("{\n"
        ".decl E v_type=G type=uw num_elts=128 align=GRF alias=<%1,0>\n"
        ".decl SW v_type=G type=uw num_elts=16 align=GRF alias=<%2,0>\n"
        ".decl BH v_type=G type=hf num_elts=256 align=GRF alias=<%0,0>\n"
        ".decl T v_type=G type=uw num_elts=256 align=GRF\n"
        ".decl TB v_type=G type=b num_elts=512 align=GRF alias=<T,0>\n"
        CVT_REG(0, 0, 0) CVT_REG(1, 0, 1) CVT_REG(2, 1, 0) CVT_REG(3, 1, 1)
        CVT_REG(4, 2, 0) CVT_REG(5, 2, 1) CVT_REG(6, 3, 0) CVT_REG(7, 3, 1)
        "}\n" : "=rw"(b) : "rw"(e), "rw"(sw));
    return b;
}
#undef CVT_REG

// One 32-row block: bitmap word bmp, sign window w, scale operand sw = (s | 0x80) * 0x0101
// -> two k16 B operands (rows 0-15, 16-31), scaled.
inline void unpack_block(__local const uint *lut, uint bmp, uint w, ushort sw, int8 *b0, int8 *b1) {
    uint e[8];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const uint m4 = (bmp >> (4 * g)) & 15u;
        e[g] = lut[(m4 << 4) | (w & 15u)];
        w >>= popcount(m4);
    }
    *b0 = cvt4((uint4)(e[0], e[1], e[2], e[3]), sw);
    *b1 = cvt4((uint4)(e[4], e[5], e[6], e[7]), sw);
}

inline ushort scale_operand(uchar s) { return (ushort)(((uint)s | 0x80u) * 0x0101u); }

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_BITCOS_FP8S_UPCVT_GEMV)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void bitcos_fp8s_upcvt_gemv(const __global dt *A, const __global uint *B,
        const __global uchar *S, const __global uint *SR, __global ct *C, EPI_ARGS,
        int M, int N, int K) {
    __local uint lut[256];
    build_lut(lut);

    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int sgn = sg % NSG_N;
    const int sgk = sg / NSG_N;
    const int n0 = (get_group_id(0) * NSG_N + sgn) * 16;
    const int m0 = get_group_id(1) * SGM;
    const int kslice = K / LS;
    const int k_begin = sgk * kslice, k_end = k_begin + kslice;

    const size_t bw = (size_t)(K / 32) * N;
    const __global uint *signs = B + bw + N;
    const uint off = n0 < N ? B[bw + n0 + lane] : 0u;
    uint rank = (LS > 1 && sgk > 0 && n0 < N) ? SR[(size_t)(sgk - 1) * N + n0 + lane] : 0u;

    acc_t acc = 0.0f;
    if (n0 < N) {
        for (int k = k_begin; k < k_end; k += STEP) {
            uint bm[2];
            intel_sub_group_2d_block_read_32b_2r16x1c((__global void *)B, N * 4, K / 32, N * 4,
                    (int2)(n0, k / 32), bm);
            const ushort sw = scale_operand(e4m3_byte(S, N, n0, k / GS));
            ushort4 ar[SGM];
            for (int r = 0; r < SGM; ++r)
                ar[r] = (SGM == 1 || m0 + r < M)
                        ? intel_sub_group_block_read_us4((const __global ushort *)(A + (size_t)(m0 + r) * K + k))
                        : (ushort4)0;
            const uint r0 = rank, r1 = r0 + popcount(bm[0]);
            rank = r1 + popcount(bm[1]);
            const uint w0 = r0 >> 5;
            const uint3 q = GATHER_SIGNS(off, w0);
#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                int8 b0, b1;
                unpack_block(lut, bm[ii], sign_window(q, w0, ii ? r1 : r0), sw, &b0, &b1);
                a_t a0, a1;
#if SGM == 1
                a0 = as_short(ar[0][2 * ii]);
                a1 = as_short(ar[0][2 * ii + 1]);
#else
                for (int r = 0; r < SGM; ++r) {
                    a0[r] = as_short(ar[r][2 * ii]);
                    a1[r] = as_short(ar[r][2 * ii + 1]);
                }
#endif
                acc = MAD(a0, b0, acc);
                acc = MAD(a1, b1, acc);
            }
        }
    }

#if LS > 1
    __local float red[(LS - 1) * NSG_N * SGM * 16];
    if (sgk > 0) {
        __local float *dst = red + (((sgk - 1) * NSG_N + sgn) * SGM) * 16;
#if SGM == 1
        dst[lane] = acc;
#else
        for (int r = 0; r < SGM; ++r) dst[r * 16 + lane] = acc[r];
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgk > 0) return;
    for (int j = 0; j < LS - 1; ++j) {
        const __local float *src = red + ((j * NSG_N + sgn) * SGM) * 16;
#if SGM == 1
        acc += src[lane];
#else
        for (int r = 0; r < SGM; ++r) acc[r] += src[r * 16 + lane];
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
#endif

// ---------------------------------------------------------------------------
// M-tiled GEMM for prefill: a sub-group computes an MT_M x MT_N tile (MT_M % 8 == 0,
// MT_N % 16 == 0), decoding each 16-column block once per 64-k step and reusing its four
// k16 B operands for all MT_M/8 row blocks. A/C through 2D block I/O (any M).
#ifndef MT_M
#define MT_M 32
#endif
#ifndef MT_N
#define MT_N 32
#endif
#ifndef WG_M
#define WG_M 1
#endif
#ifndef WG_N
#define WG_N 4
#endif
#define MB (MT_M / 8)
#define NB (MT_N / 16)

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_BITCOS_FP8S_UPCVT_GEMM_MT)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_fp8s_upcvt_gemm_mt(const __global dt *A, const __global uint *B,
        const __global uchar *S, const __global uint *SR, __global ct *C, EPI_ARGS,
        int M, int N, int K) {
    __local uint lut[256];
    build_lut(lut);

    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int m0 = (get_group_id(1) * WG_M + sg / WG_N) * MT_M;
    const int n0 = (get_group_id(0) * WG_N + sg % WG_N) * MT_N;
    const size_t bw = (size_t)(K / 32) * N;
    const __global uint *signs = B + bw + N;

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
            if (n0 + 16 * j >= N) continue;  // uniform across the sub-group
            uint bm[2];
            intel_sub_group_2d_block_read_32b_2r16x1c((__global void *)B, N * 4, K / 32, N * 4,
                    (int2)(n0 + 16 * j, k / 32), bm);
            const ushort sw = scale_operand(e4m3_byte_2d(S, N, K, n0 + 16 * j, k / GS));
            const uint r0 = rank[j], r1 = r0 + popcount(bm[0]);
            rank[j] = r1 + popcount(bm[1]);
            const uint w0 = r0 >> 5;
            const uint3 q = GATHER_SIGNS(off[j], w0);
#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                int8 b0, b1;
                unpack_block(lut, bm[ii], sign_window(q, w0, ii ? r1 : r0), sw, &b0, &b1);
                for (int i = 0; i < MB; ++i) {
                    acc[i][j] = MAD(as_short8(vload8(0, a[i][2 * ii])), b0, acc[i][j]);
                    acc[i][j] = MAD(as_short8(vload8(0, a[i][2 * ii + 1])), b1, acc[i][j]);
                }
            }
        }
    }

    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) {
            // barrier: keeps IGC from folding the store conversion into the K loop (spills)
            float8 v = acc[i][j];
            __asm__ volatile("" : "+rw"(v));
            epi_store8x16(C, Other, Bias, M, N, m0 + 8 * i, n0 + 16 * j, v);
        }
}
#endif
