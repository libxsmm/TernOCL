// OpenCL port of the xetla BITCOS ternary GEMM/GEMV with 16-bit activations
// (xetla/include/experimental/group/gemm/impl/bitcos_fp16_upcvt_xmx_xe.hpp as
// built by the vLLM plugin: BITCOS_FP16_LUT, BITCOS_SIGN_GATHER4/3):
//
//   C[m,n] = DT( sum_k A[m,k] * code(k,n) * S[k/128, n] ),  code in {-1, 0, +1}
//
//   A : DT [M, K] row-major, S : DT [K/128, N], C : ct [M, N] (epilogue.clh)
//   B : uint32 buffer, three planes back to back (common/bitcos.hpp):
//       bitmap  [K/32][N]  bit c of word (kp, n) = weight(kp*32+c, n) != 0
//       offsets [N]        first sign word of column n
//       signs   bitstream  one bit per non-zero, column-major in k, 1 -> -1
//   SR: slice_ranks [LS-1][N], non-zeros of column n above slice boundary s*K/LS
//
// Unpack, per lane (= output column) and 64-k step, as xetla:
//   - one 2D block read gives the two 32-row bitmap words;
//   - the column's rank (its cursor into the sign stream) advances by one
//     popcount per 32-row block, and one 3-dword gather at word rank/32 covers
//     the sign windows of both blocks (a block consumes at most 32 bits);
//   - each block is decoded as 8 four-row groups: the presence nibble and the
//     next four sign bits index a 256-entry SLM table of four DT codes {0, +1,
//     -1} in VNNI order (a 4-bit pdep), the window then shifts by
//     popcount(nibble);
//   - two DPAS of k = 16 per block, fp32 accumulate.
// Scale apply (S is constant over a 64-k step):
//   - POST_SCALE (GEMV default, fp16 and bf16): the table holds DT +-1, the
//     step's DPAS sum into a zeroed fp32 partial, and acc += partial * s;
//   - VISA_HMUL (gemm_mt fp16 default): xetla's two SIMD32 hf multiplies of
//     the looked-up dwords by s, as inline vISA;
//   - SIMT_HMUL: the same in plain OpenCL (half4 * half), which IGC de- and
//     re-interleaves (369 vs 213 loop instructions);
//   - INT_APPLY (gemm_mt bf16 default, bf16 has no 16-bit multiply): the
//     table holds 0 / 0x7fff / 0xffff and one AND with (s | 0x8000) gives
//     0 / +s / -s exactly.
// -DINT_APPLY / -DVISA_HMUL / -DSIMT_HMUL select that apply for both kernels.
// Work decomposition: SGM rows per sub-group (DPAS repeat count), NSG_N
// sub-groups along N, LS sub-groups splitting K (reduced through SLM; slice s
// starts at the column's rank SR[s-1]). Requires N % 16 == 0 and
// K % (64 * LS) == 0.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifdef BF16
#define MAD intel_sub_group_bf16_bf16_matrix_mad_k16
#define TOF(h) as_float((uint)(h) << 16)
#define TOF8(h8) as_float8(convert_uint8(h8) << 16)
#define TO_DT(x) intel_convert_bfloat16_as_ushort(x)
#define TO_DT8(x) intel_convert_bfloat168_as_ushort8(x)
#define DT_ONE 0x3f80u
#else
#define MAD intel_sub_group_f16_f16_matrix_mad_k16
#define TOF(h) convert_float(as_half(h))
#define TOF8(h8) convert_float8(as_half8(h8))
#define TO_DT(x) as_ushort(convert_half(x))
#define TO_DT8(x) as_ushort8(convert_half8(x))
#define DT_ONE 0x3c00u
#endif
typedef ushort dt;  // raw DT bits

#define AP_POST 0
#define AP_INT 1
#define AP_VISA 2
#define AP_SIMT 3
#if defined(INT_APPLY)
#define GEMV_AP AP_INT
#define MT_AP AP_INT
#elif defined(VISA_HMUL) && !defined(BF16)
#define GEMV_AP AP_VISA
#define MT_AP AP_VISA
#elif defined(SIMT_HMUL) && !defined(BF16)
#define GEMV_AP AP_SIMT
#define MT_AP AP_SIMT
#elif defined(BF16)
#define GEMV_AP AP_POST
#define MT_AP AP_INT
#else
#define GEMV_AP AP_POST
#define MT_AP AP_VISA
#endif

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


#ifndef NO_SIGN_CACHE_HINT
// IGC's LSC load with an explicit cache control: XeTLA gathers the sign words
// L1-cached / L3-cached (load.ugm.d32x3.ca.ca); a column's next steps re-read them.
enum LSC_LDCC { LSC_LDCC_DEFAULT = 0, LSC_LDCC_L1UC_L3UC = 1, LSC_LDCC_L1UC_L3C = 2,
    LSC_LDCC_L1C_L3UC = 3, LSC_LDCC_L1C_L3C = 4 };
uint3 __builtin_IB_lsc_load_global_uint3(const __global uint3 *base, int imm_elem_off,
        enum LSC_LDCC cache);
#define LOAD_SIGNS(p) __builtin_IB_lsc_load_global_uint3((const __global uint3 *)(p), 0, LSC_LDCC_L1C_L3C)
#else
#define LOAD_SIGNS(p) vload3(0, (p))
#endif

// The 3-word sign window at word w of the stream that starts at o. SIGN_IL
// (common/bitcos.hpp bitcos_interleave_signs): word w of a column at o + 16*w,
// so lanes at the same w read one 64 B line.
#ifdef SIGN_IL
#define GATHER_SIGNS(o, w) (uint3)(signs[(o) + 16 * (w)], signs[(o) + 16 * (w) + 16], signs[(o) + 16 * (w) + 32])
#else
#define GATHER_SIGNS(o, w) LOAD_SIGNS(signs + (o) + (w))
#endif

// Entry (m, s), m = presence nibble of rows 4g..4g+3, s = next four compact
// sign bits: row i is 0 if absent, else the sign bit of rank sum(m_j, j < i).
// Codes: AND masks 0x7fff / 0xffff for AP_INT, DT +1 / -1 otherwise.
// LUT_T: entry (m, s) at s << 4 | m, so a fixed presence nibble (z near 0 or 1) with random
// signs gathers entries 128 B apart; adjacent distinct entries in one gather are slow on Xe2-LPG.
#ifdef LUT_T
#define LUT_IDX(m, s) (((s) << 4) | (m))
#else
#define LUT_IDX(m, s) (((m) << 4) | (s))
#endif

inline void build_lut(__local uint2 *lut, int ap) {
    const uint CODE_POS = ap == AP_INT ? 0x7fffu : DT_ONE, CODE_NEG = ap == AP_INT ? 0xffffu : DT_ONE | 0x8000u;
    const int n = get_local_size(0);
    for (int idx = get_local_id(0); idx < 256; idx += n) {
        const uint m = (uint)idx >> 4, s = (uint)idx & 15u;
        uint c[4];
        uint r = 0;
        for (int i = 0; i < 4; ++i) {
            const uint p = (m >> i) & 1u;
            c[i] = p ? (((s >> r) & 1u) ? CODE_NEG : CODE_POS) : 0u;
            r += p;
        }
        lut[LUT_IDX(m, s)] = (uint2)(c[0] | (c[1] << 16), c[2] | (c[3] << 16));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// Sign window at bit `rank` from the gathered words q (q.x holds word w0 =
// rank0/32 of this step; rank/32 - w0 is 0 or 1).
inline uint sign_window(uint3 q, uint w0, uint rank) {
    const uint m = (rank >> 5) - w0;
    const uint lo = m ? q.y : q.x, hi = m ? q.z : q.y;
    const uint sh = rank & 31u;
    return (lo >> sh) | ((hi << ((32u - sh) & 31u)) & (sh ? 0xffffffffu : 0u));
}

// One block: bitmap word bmp, sign window w -> two k16 VNNI B operands.
#ifndef BF16
// xetla's scale apply: the two looked-up dwords per lane (4 interleaved hf codes)
// times the lane's scale replicated in both halves, as two SIMD32 hf muls in place
// (SIMT half4 * half would de-interleave into 4 SIMD16 muls and re-interleave).
inline uint2 hmul2(uint2 e, uint s2) {
    uint2 r;
    __asm__("{\n"
        ".decl EH v_type=G type=hf num_elts=64 align=GRF alias=<%1,0>\n"
        ".decl RH v_type=G type=hf num_elts=64 align=GRF alias=<%0,0>\n"
        ".decl SH v_type=G type=hf num_elts=32 align=GRF alias=<%2,0>\n"
        "mul (M1_NM, 32) RH(0,0)<1> EH(0,0)<1;1,0> SH(0,0)<1;1,0>\n"
        "mul (M1_NM, 32) RH(1,0)<1> EH(1,0)<1;1,0> SH(0,0)<1;1,0>\n"
        "}\n" : "=rw"(r) : "rw"(e), "rw"(s2));
    return r;
}
#endif

// sx: the scale operand of `ap` (unused for AP_POST).
inline void unpack_block(__local const uint2 *lut, uint bmp, uint w, uint sx, int ap, int8 *b0, int8 *b1) {
    uint d[16];
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const uint m4 = (bmp >> (4 * g)) & 15u;
        uint2 e = lut[LUT_IDX(m4, w & 15u)];
        w >>= popcount(m4);
        if (ap == AP_INT) e &= sx;
#ifndef BF16
        else if (ap == AP_VISA) e = hmul2(e, sx);
        else if (ap == AP_SIMT) e = as_uint2(as_half4(e) * as_half2(sx).x);
#endif
        d[2 * g] = e.x;
        d[2 * g + 1] = e.y;
    }
    *b0 = as_int8((uint8)(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]));
    *b1 = as_int8((uint8)(d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]));
}

inline uint scale_operand(uint sc, int ap) {
    return ap == AP_INT ? (sc | 0x8000u) * 0x10001u : ap == AP_VISA ? sc * 0x10001u : sc;
}

#if defined(LUT_HB) || defined(U2) || defined(A2D)
// Experimental GEMV (fp16, post-scale, SGM = 1), the ideas of the whole-kernel vISA (PR #3):
//   LUT_HB: 4-byte table entries holding the four fp16 high bytes (low bytes are 0 for 0/+-1),
//           widened in registers -> half the SLM bytes per lookup;
//   U2:     128 K rows per iteration, one scale per 128-row group, two 3-word sign gathers;
//   A2D:    activations by a 2D block read of A viewed as a 32-wide fp16 surface.
#if defined(BF16) || GEMV_AP != AP_POST || SGM != 1
#error "LUT_HB / U2 / A2D: fp16 post-scale GEMV with SGM = 1 only"
#endif
#if defined(LB0) && LS > 1
#undef LB0  // the K-slice reduction array shares SLM: the LUT offset is not known to be 0
#endif
#ifdef U2
#define KSTEP 128
#else
#define KSTEP 64
#endif
#define NBLK (KSTEP / 32)
#ifndef HB_WIDEN
#define HB_WIDEN 2
#endif
#ifndef HB_BYTES
#define HB_BYTES 4
#endif
#ifndef LUT_ENTRIES
#define LUT_ENTRIES 256
#endif

#ifdef PM
// 16-entry table on the presence nibble m only, codes +-2 (fp16 high byte 0x40 / 0xc0: presence = bit 6, sign = bit 7),
// rows 0-3 in bytes 1, 3, 0, 2 (HB_WIDEN 2). Entry (MM, MD): MD = bit 7 of the present rows' bytes, MM = sum of
// 2^(t_j - j) over present rows j-th in rank, so (s * MM) & MD deposits the compact signs s carry-free (copies are
// >= 8 bits apart, each 4 wide). Codes: (MD >> 1) | ((s * MM) & MD).
#define CODE_SCALE 0.5f
#undef LUT_ENTRIES
#define LUT_ENTRIES 16
typedef uint2 lut_t;
inline uint2 pm_entry(uint m) {
    uint mm = 0, md = 0, j = 0;
    for (int i = 0; i < 4; ++i)
        if ((m >> i) & 1u) {
            const uint t = 8u * (i == 0 ? 1u : i == 1 ? 3u : i == 2 ? 0u : 2u) + 7u;
            mm |= 1u << (t - j);
            md |= 1u << t;
            ++j;
        }
    return (uint2)(mm, md);
}
inline void build_lut_gemv(__local uint2 *lut) {
    for (int idx = get_local_id(0); idx < 16; idx += get_local_size(0)) lut[idx] = pm_entry((uint)idx);
    barrier(CLK_LOCAL_MEM_FENCE);
}
#define LRP 0
#define REP 1
#define lut_codes(e) ((uint2)((uint)(e).x, (uint)(e).y))
#elif defined(LUT_HB) && HB_BYTES != 4
// HB_BYTES = 2 / 1: codes 0 / +2 / -2 (fp16 0x0000 / 0x4000 / 0xc000) use only bits 14-15, so a code is a 2-bit
// field (bit0 -> 14, bit1 -> 15): code i at bits 6-2i..7-2i of a byte (<< 8 for ushort entries). The table's
// factor 2 is undone in the post-scale.
#define CODE_SCALE 0.5f
#define LRP 0
#define REP 1
#if HB_BYTES == 2
typedef ushort lut_t;
#define HB_SH 8
#else
typedef uchar lut_t;
#define HB_SH 0
#endif
inline void build_lut_gemv(__local lut_t *lut) {
    const int n = get_local_size(0);
    for (int idx = get_local_id(0); idx < 256; idx += n) {
        const uint m = (uint)idx >> 4, s = (uint)idx & 15u;
        uint v = 0, r = 0;
        for (int i = 0; i < 4; ++i) {
            const uint p = (m >> i) & 1u;
            v |= (p ? (((s >> r) & 1u) ? 3u : 1u) : 0u) << (6 - 2 * i);
            r += p;
        }
        lut[LUT_IDX(m, s)] = (lut_t)(v << HB_SH);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
inline uint2 lut_codes(uint e) {
#ifdef HB_MUL
    return (uint2)((e * (0x04000100u >> HB_SH)) & 0xc000c000u, (e * (0x40001000u >> HB_SH)) & 0xc000c000u);
#else
    return (uint2)(((e << (8 - HB_SH)) | (e << (26 - HB_SH))) & 0xc000c000u,
                   ((e << (12 - HB_SH)) | (e << (30 - HB_SH))) & 0xc000c000u);
#endif
}
#elif defined(LUT_HB)
#define CODE_SCALE 1.0f
typedef uint lut_t;
#ifndef LRP
#define LRP 0
#endif
#define REP (1 << LRP)
// LRP > 0: REP lane-private copies of every entry (entry e, copy c at dword e * REP + c) -> conflict-free SLM gathers
inline void build_lut_gemv(__local uint *lut) {
    const int n = get_local_size(0);
    for (int idx = get_local_id(0); idx < 256 * REP; idx += n) {
        const uint m = ((uint)idx >> LRP) >> 4, s = ((uint)idx >> LRP) & 15u;
        uint v = 0, r = 0;
        for (int i = 0; i < 4; ++i) {
            const uint p = (m >> i) & 1u;
            const uint hb = p ? (((s >> r) & 1u) ? (DT_ONE | 0x8000u) >> 8 : DT_ONE >> 8) : 0u;
#if HB_WIDEN == 0 || HB_WIDEN == 1
            v |= hb << (8 * i);
#else
            v |= hb << (i == 0 ? 8 : i == 1 ? 24 : i == 2 ? 0 : 16);  // codes 0,1 in bytes 1,3; codes 2,3 in bytes 0,2
#endif
            r += p;
        }
#ifdef PROBE_LUTZ
        v &= PROBE_LUTZ;
#endif
        lut[(LUT_IDX(m, s) << LRP) | ((uint)idx & (REP - 1u))] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
inline uint2 lut_codes(uint e) {
#if HB_WIDEN == 1
    const uchar4 c = as_uchar4(e);
    return as_uint2((uchar8)(0, c.x, 0, c.y, 0, c.z, 0, c.w));
#elif HB_WIDEN == 0
    return (uint2)(((e & 0xffu) << 8) | ((e & 0xff00u) << 16), ((e >> 8) & 0xff00u) | (e & 0xff000000u));
#else
    return (uint2)(e & 0xff00ff00u, (e << 8) & 0xff00ff00u);
#endif
}
#else
#define CODE_SCALE 1.0f
typedef uint2 lut_t;
#define LRP 0
#define REP 1
#define build_lut_gemv(l) build_lut(l, AP_POST)
#define lut_codes(e) (e)
#endif

#if defined(SLM32) && defined(NPS) && defined(LUT_HB) && HB_BYTES == 4
// two lookups (two GRFs of 16 SLM byte addresses) in one SIMD32 gather message
inline uint2 slm_gather32(uint2 a) {
    uint2 r;
    __asm__ volatile("{\n"
        ".decl AD v_type=G type=ud num_elts=32 align=GRF alias=<%1,0>\n"
        ".decl RD v_type=G type=ud num_elts=32 align=GRF alias=<%0,0>\n"
        "lsc_load.slm (M1_NM, 32) RD:d32 flat[AD]:a32\n"
        "}\n" : "=rw"(r) : "rw"(a));
    return r;
}
// two SLM32 results (lookups g..g+3) -> one k16 B operand: codes 0,1 by an AND, codes 2,3 by one 16-bit shl per GRF
inline int8 widen4(uint2 r0, uint2 r1) {
    int8 b;
    __asm__("{\n"
        ".decl X0 v_type=G type=ud num_elts=32 align=GRF alias=<%1,0>\n"
        ".decl X1 v_type=G type=ud num_elts=32 align=GRF alias=<%2,0>\n"
        ".decl W0 v_type=G type=uw num_elts=64 align=GRF alias=<%1,0>\n"
        ".decl W1 v_type=G type=uw num_elts=64 align=GRF alias=<%2,0>\n"
        ".decl BD v_type=G type=ud num_elts=128 align=GRF alias=<%0,0>\n"
        ".decl BW v_type=G type=uw num_elts=256 align=GRF alias=<%0,0>\n"
        "and (M1_NM, 16) BD(0,0)<1> X0(0,0)<1;1,0> 0xff00ff00:ud\n"
        "shl (M1_NM, 32) BW(1,0)<1> W0(0,0)<1;1,0> 0x8:uw\n"
        "and (M1_NM, 16) BD(2,0)<1> X0(1,0)<1;1,0> 0xff00ff00:ud\n"
        "shl (M1_NM, 32) BW(3,0)<1> W0(1,0)<1;1,0> 0x8:uw\n"
        "and (M1_NM, 16) BD(4,0)<1> X1(0,0)<1;1,0> 0xff00ff00:ud\n"
        "shl (M1_NM, 32) BW(5,0)<1> W1(0,0)<1;1,0> 0x8:uw\n"
        "and (M1_NM, 16) BD(6,0)<1> X1(1,0)<1;1,0> 0xff00ff00:ud\n"
        "shl (M1_NM, 32) BW(7,0)<1> W1(1,0)<1;1,0> 0x8:uw\n"
        "}\n" : "=rw"(b) : "rw"(r0), "rw"(r1));
    return b;
}
#if defined(PK) && defined(LB0) && !defined(LUT_T) && LRP == 0
// Packed decode of one 32-row block: lane word 0 runs groups 0-3, word 1 groups 4-7 on the window advanced by
// popcount(bmp & 0xffff), so each SIMD32 16-bit op serves two lookups. a_j = SLM offsets of groups j and j + 4.
#define PK_M(SH, N) SH " (M1_NM, 32) M(0,0)<1> BW(0,0)<1;1,0> " N ":uw\n" \
    "and (M1_NM, 32) M(0,0)<1> M(0,0)<1;1,0> 0x3c0:uw\n" \
    "shl (M1_NM, 32) PS(0,0)<1> P(0,0)<1;1,0> 0x2:uw\n" \
    "bfn.xec (M1_NM, 32) O(0,0)<1> PS(0,0)<1;1,0> M(0,0)<1;1,0> 0x3c:uw\n"
#define PK_ADV "cbit (M1_NM, 32) C(0,0)<1> M(0,0)<1;1,0>\n" \
    "shr (M1_NM, 32) P(0,0)<1> P(0,0)<1;1,0> C(0,0)<1;1,0>\n"
#define PK_OUT(A) "mov (M1_NM, 16) " A "(0,0)<1> O(0,0)<2;1,0>\n" \
    "mov (M1_NM, 16) " A "(1,0)<1> O(0,1)<2;1,0>\n"
inline void pk_offsets(uint bmp, uint w, uint2 *a0, uint2 *a1, uint2 *a2, uint2 *a3) {
    uint2 o0, o1, o2, o3;
    __asm__("{\n"
        ".decl BW v_type=G type=uw num_elts=32 align=GRF alias=<%4,0>\n"
        ".decl WD v_type=G type=ud num_elts=16 align=GRF alias=<%5,0>\n"
        ".decl WW v_type=G type=uw num_elts=32 align=GRF alias=<%5,0>\n"
        ".decl CB v_type=G type=ud num_elts=32 align=GRF\n"
        ".decl T v_type=G type=ud num_elts=16 align=GRF\n"
        ".decl TW v_type=G type=uw num_elts=32 align=GRF alias=<T,0>\n"
        ".decl P v_type=G type=uw num_elts=32 align=GRF\n"
        ".decl M v_type=G type=uw num_elts=32 align=GRF\n"
        ".decl C v_type=G type=ud num_elts=32 align=GRF\n"
        ".decl PS v_type=G type=uw num_elts=32 align=GRF\n"
        ".decl O v_type=G type=uw num_elts=32 align=GRF\n"
        ".decl A0 v_type=G type=ud num_elts=32 align=GRF alias=<%0,0>\n"
        ".decl A1 v_type=G type=ud num_elts=32 align=GRF alias=<%1,0>\n"
        ".decl A2 v_type=G type=ud num_elts=32 align=GRF alias=<%2,0>\n"
        ".decl A3 v_type=G type=ud num_elts=32 align=GRF alias=<%3,0>\n"
        "cbit (M1_NM, 32) CB(0,0)<1> BW(0,0)<1;1,0>\n"
        "shr (M1_NM, 16) T(0,0)<1> WD(0,0)<1;1,0> CB(0,0)<2;1,0>\n"
        "mov (M1_NM, 16) P(0,0)<2> WW(0,0)<2;1,0>\n"
        "mov (M1_NM, 16) P(0,1)<2> TW(0,0)<2;1,0>\n"
        PK_M("shl", "0x6") PK_ADV PK_OUT("A0")
        PK_M("shl", "0x2") PK_ADV PK_OUT("A1")
        PK_M("shr", "0x2") PK_ADV PK_OUT("A2")
        PK_M("shr", "0x6") PK_OUT("A3")
        "}\n" : "=rw"(o0), "=rw"(o1), "=rw"(o2), "=rw"(o3) : "rw"(bmp), "rw"(w));
    *a0 = o0; *a1 = o1; *a2 = o2; *a3 = o3;
}
#undef PK_M
#undef PK_ADV
#undef PK_OUT
// r_j = (lookup j, lookup j + 4) -> b0 = lookups 0-3, b1 = lookups 4-7
#define PK_W(D, DW, X, W, H, R0, R1) \
    "and (M1_NM, 16) " D "(" R0 ",0)<1> " X "(" H ",0)<1;1,0> 0xff00ff00:ud\n" \
    "shl (M1_NM, 32) " DW "(" R1 ",0)<1> " W "(" H ",0)<1;1,0> 0x8:uw\n"
inline void pk_widen(uint2 r0, uint2 r1, uint2 r2, uint2 r3, int8 *b0, int8 *b1) {
    int8 x, y;
    __asm__("{\n"
        ".decl X0 v_type=G type=ud num_elts=32 align=GRF alias=<%2,0>\n"
        ".decl X1 v_type=G type=ud num_elts=32 align=GRF alias=<%3,0>\n"
        ".decl X2 v_type=G type=ud num_elts=32 align=GRF alias=<%4,0>\n"
        ".decl X3 v_type=G type=ud num_elts=32 align=GRF alias=<%5,0>\n"
        ".decl W0 v_type=G type=uw num_elts=64 align=GRF alias=<%2,0>\n"
        ".decl W1 v_type=G type=uw num_elts=64 align=GRF alias=<%3,0>\n"
        ".decl W2 v_type=G type=uw num_elts=64 align=GRF alias=<%4,0>\n"
        ".decl W3 v_type=G type=uw num_elts=64 align=GRF alias=<%5,0>\n"
        ".decl XD v_type=G type=ud num_elts=128 align=GRF alias=<%0,0>\n"
        ".decl XW v_type=G type=uw num_elts=256 align=GRF alias=<%0,0>\n"
        ".decl YD v_type=G type=ud num_elts=128 align=GRF alias=<%1,0>\n"
        ".decl YW v_type=G type=uw num_elts=256 align=GRF alias=<%1,0>\n"
        PK_W("XD", "XW", "X0", "W0", "0", "0", "1") PK_W("XD", "XW", "X1", "W1", "0", "2", "3")
        PK_W("XD", "XW", "X2", "W2", "0", "4", "5") PK_W("XD", "XW", "X3", "W3", "0", "6", "7")
        PK_W("YD", "YW", "X0", "W0", "1", "0", "1") PK_W("YD", "YW", "X1", "W1", "1", "2", "3")
        PK_W("YD", "YW", "X2", "W2", "1", "4", "5") PK_W("YD", "YW", "X3", "W3", "1", "6", "7")
        "}\n" : "=rw"(x), "=rw"(y) : "rw"(r0), "rw"(r1), "rw"(r2), "rw"(r3));
    *b0 = x;
    *b1 = y;
}
#undef PK_W
#endif
#endif

inline void unpack_block_gemv(__local const lut_t *lut, uint bmp, uint w, int8 *b0, int8 *b1) {
    uint d[16];
#ifdef PM
#ifdef PMS
    const uint2 pe = pm_entry(get_sub_group_local_id());
#endif
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const uint m = (bmp >> (4 * g)) & 15u;
        const uint s = w & 15u;
        w >>= popcount(m);
#ifdef PMS
        const uint2 e = (uint2)(intel_sub_group_shuffle(pe.x, m), intel_sub_group_shuffle(pe.y, m));
#else
        const uint2 e = lut[m];
#endif
        const uint hb = (e.y >> 1) | ((s * e.x) & e.y);
        d[2 * g] = hb & 0xff00ff00u;
        d[2 * g + 1] = (hb << 8) & 0xff00ff00u;
    }
    *b0 = as_int8((uint8)(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]));
    *b1 = as_int8((uint8)(d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]));
    return;
#endif
#if defined(SLM32) && defined(NPS) && defined(LUT_HB) && HB_BYTES == 4
#ifdef LB0
    const uint lb = 0u;  // the LUT is the kernel's only SLM object (validated)
#else
    const uint lb = (uint)(size_t)lut;
#endif
#if defined(PK) && defined(LB0) && !defined(LUT_T) && LRP == 0
    uint2 a0, a1, a2, a3;
    pk_offsets(bmp, w, &a0, &a1, &a2, &a3);
    pk_widen(slm_gather32(a0), slm_gather32(a1), slm_gather32(a2), slm_gather32(a3), b0, b1);
    return;
#endif
#if LRP == 5  // 32 copies: lookup g even reads copy lane, g odd copy lane + 16 (one SIMD32 message, 32 banks)
    const uint lb0 = lb + 4 * get_sub_group_local_id(), lb1 = lb0 + 64;
#else
    const uint lb0 = lb + 4 * (get_sub_group_local_id() & (REP - 1)), lb1 = lb0;
#endif
    uint o[8];
#define SHF(x, n) ((n) >= 0 ? (x) >> (n) : (x) << -(n))
#pragma unroll
    for (int g = 0; g < 8; ++g) {
#ifdef LUT_T
        const uint ms = SHF(bmp, 4 * g - 2 - LRP) & (0x3cu << LRP);
        o[g] = (g & 1 ? lb1 : lb0) + (ms | ((w << (6 + LRP)) & (0x3c0u << LRP)));
#elif defined(PROBE_MMASK) || defined(PROBE_SMASK)
#ifndef PROBE_MMASK
#define PROBE_MMASK 0x3c0u
#endif
#ifndef PROBE_SMASK
#define PROBE_SMASK 0x3cu
#endif
        const uint pz = get_num_groups(1) > 100000u ? ~0u : 0u;  // runtime 0: keeps the probe masks unfolded
        const uint ms = SHF(bmp, 4 * g - 6 - LRP) & ((PROBE_MMASK | (0x3c0u & pz)) << LRP);
        o[g] = (g & 1 ? lb1 : lb0) + (ms | ((w << (2 + LRP)) & ((PROBE_SMASK | (0x3cu & pz)) << LRP)));
#else
        const uint ms = SHF(bmp, 4 * g - 6 - LRP) & (0x3c0u << LRP);
        o[g] = (g & 1 ? lb1 : lb0) + (ms | ((w << (2 + LRP)) & (0x3cu << LRP)));
#endif
        w >>= popcount(ms);
    }
#undef SHF
#ifdef W16
    uint2 rr[4];
#pragma unroll
    for (int g = 0; g < 8; g += 2) rr[g / 2] = slm_gather32((uint2)(o[g], o[g + 1]));
    *b0 = widen4(rr[0], rr[1]);
    *b1 = widen4(rr[2], rr[3]);
    return;
#endif
#pragma unroll
    for (int g = 0; g < 8; g += 2) {
#if defined(PROBE_SLM)
        // probes (wrong codes): conflict-free lane-private SLM addresses / no SLM read, same decode work
        __asm__ volatile("" :: "rw"(o[g]), "rw"(o[g + 1]));
        const uint2 r = slm_gather32((uint2)(lb + 4 * get_sub_group_local_id(), lb + 64 + 4 * get_sub_group_local_id()));
#elif defined(PROBE_NOSLM)
        const uint2 r = (uint2)(o[g], o[g + 1]);
#else
        const uint2 r = slm_gather32((uint2)(o[g], o[g + 1]));
#endif
        const uint2 e0 = lut_codes(r.x), e1 = lut_codes(r.y);
        d[2 * g] = e0.x;
        d[2 * g + 1] = e0.y;
        d[2 * g + 2] = e1.x;
        d[2 * g + 3] = e1.y;
    }
#else
#pragma unroll
    for (int g = 0; g < 8; ++g) {
#if defined(NPS) && defined(LUT_HB) && HB_BYTES == 4
        // the presence nibble extracted straight into its LUT byte-offset field (popcount is shift-invariant)
#ifdef LUT_T
        const uint ms = (g ? bmp >> (4 * g - 2) : bmp << 2) & 0x3cu;
        const uint off = ms | ((w << 6) & 0x3c0u);
#else
        const uint ms = (g >= 2 ? bmp >> (4 * g - 6) : bmp << (6 - 4 * g)) & 0x3c0u;
        const uint off = ms | ((w << 2) & 0x3cu);
#endif
        const uint2 e = lut_codes(*(__local const uint *)((__local const uchar *)lut + off));
        w >>= popcount(ms);
#else
        const uint m4 = (bmp >> (4 * g)) & 15u;
        const uint2 e = lut_codes(lut[LUT_IDX(m4, w & 15u)]);
        w >>= popcount(m4);
#endif
        d[2 * g] = e.x;
        d[2 * g + 1] = e.y;
    }
#endif
    *b0 = as_int8((uint8)(d[0], d[1], d[2], d[3], d[4], d[5], d[6], d[7]));
    *b1 = as_int8((uint8)(d[8], d[9], d[10], d[11], d[12], d[13], d[14], d[15]));
}

#if defined(SGP) && defined(SIGN_IL)
// one 64-bit base, the two other words at constant offsets (LSC immediate offsets, no per-word 64-bit math)
inline uint3 gather_signs_p(const __global uint *signs, uint o, uint w) {
    const __global uint *p = signs + (o + 16u * w);
    return (uint3)(p[0], p[16], p[32]);
}
#define GATHER_SIGNS_G(o, w) gather_signs_p(signs, o, w)
#else
#define GATHER_SIGNS_G(o, w) GATHER_SIGNS(o, w)
#endif

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void bitcos_fp16_upcvt_gemv(const __global dt *A, const __global uint *B,
        const __global dt *S, const __global uint *SR, __global ct *C, EPI_ARGS,
        int M, int N, int K) {
    __local lut_t lut[LUT_ENTRIES * REP];
    build_lut_gemv(lut);
#ifdef LB0
    __asm__ volatile("" :: "rw"((uint)(size_t)lut));  // the asm gathers read it; keeps the table stores alive
#endif

    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int sgn = sg % NSG_N;
    const int sgk = sg / NSG_N;
    const int n0 = (get_group_id(0) * NSG_N + sgn) * 16;
    const int m0 = get_group_id(1);
    const int kslice = K / LS;
    const int k_begin = sgk * kslice, k_end = k_begin + kslice;

    const size_t bw = (size_t)(K / 32) * N;
    const __global uint *signs = B + bw + N;
#ifdef PROBE_NODRAM
    const int nd = n0 & (get_num_groups(1) > 100000u ? ~0 : 0);  // runtime 0: every sub-group decodes tile 0 (cache-resident)
#else
    const int nd = n0;
#endif
    const uint off = n0 < N ? B[bw + nd + lane] : 0u;
    uint rank = (LS > 1 && sgk > 0 && n0 < N) ? SR[(size_t)(sgk - 1) * N + nd + lane] : 0u;
    const __global dt *Arow = A + (size_t)m0 * K;
#if defined(SPTR) && defined(U2)
    const __global dt *Sp = S + (size_t)(k_begin / GS) * N + nd;
#endif

    float acc = 0.0f;
#ifdef PROBE_ALU
    uint junk = lane;
#endif
    if (n0 < N) {
        for (int k = k_begin; k < k_end; k += KSTEP) {
            uint bm[NBLK];
#ifdef U2
            intel_sub_group_2d_block_read_32b_4r16x1c((__global void *)B, N * 4, K / 32, N * 4, (int2)(nd, k / 32), bm);
#else
            intel_sub_group_2d_block_read_32b_2r16x1c((__global void *)B, N * 4, K / 32, N * 4, (int2)(n0, k / 32), bm);
#endif
#if defined(SPTR) && defined(U2)
            const uint sc = intel_sub_group_block_read_us((const __global ushort *)Sp);
            Sp += N;
#else
            const uint sc = intel_sub_group_block_read_us((const __global ushort *)(S + (size_t)(k / GS) * N + nd));
#endif
            // a(b, h) = A[k + 32 b + 16 h + lane]
#ifdef A2D
            ushort ar[2 * NBLK];  // [h][b]
#ifdef U2
            intel_sub_group_2d_block_read_16b_4r16x2c((__global void *)Arow, 64, K / 32, 64, (int2)(0, k / 32), ar);
#else
            intel_sub_group_2d_block_read_16b_2r16x2c((__global void *)Arow, 64, K / 32, 64, (int2)(0, k / 32), ar);
#endif
#define AE(b, h) ar[(h) * NBLK + (b)]
#else
#ifdef U2
            const ushort8 ar = intel_sub_group_block_read_us8((const __global ushort *)(Arow + k));
#else
            const ushort4 ar = intel_sub_group_block_read_us4((const __global ushort *)(Arow + k));
#endif
#define AE(b, h) ar[2 * (b) + (h)]
#endif
            uint r[NBLK + 1];
            r[0] = rank;
#pragma unroll
            for (int b = 0; b < NBLK; ++b) r[b + 1] = r[b] + popcount(bm[b]);
            rank = r[NBLK];
            const uint w0 = r[0] >> 5;
            const uint3 q0 = GATHER_SIGNS_G(off, w0);
#ifdef U2
            const uint w2 = r[2] >> 5;
            const uint3 q2 = GATHER_SIGNS_G(off, w2);
#endif
#ifdef PFD
            if (k + PFD * KSTEP < k_end)
#ifdef U2
                intel_sub_group_2d_block_prefetch_32b_4r16x1c((__global void *)B, N * 4, K / 32, N * 4,
                        (int2)(n0, (k + PFD * KSTEP) / 32));
#else
                intel_sub_group_2d_block_prefetch_32b_2r16x1c((__global void *)B, N * 4, K / 32, N * 4,
                        (int2)(n0, (k + PFD * KSTEP) / 32));
#endif
#endif
            float p = 0.0f;
#pragma unroll
            for (int b = 0; b < NBLK; ++b) {
                int8 b0, b1;
#ifdef U2
                const uint sw = b < 2 ? sign_window(q0, w0, r[b]) : sign_window(q2, w2, r[b]);
#else
                const uint sw = sign_window(q0, w0, r[b]);
#endif
                unpack_block_gemv(lut, bm[b], sw, &b0, &b1);
#ifdef PROBE_ALU
                for (int i = 0; i < PROBE_ALU; ++i)
#ifdef PROBE_W32
                    __asm__ volatile("{\n.decl JW v_type=G type=uw num_elts=32 align=GRF alias=<%0,0>\n"
                        ".decl SW v_type=G type=uw num_elts=32 align=GRF alias=<%1,0>\n"
                        "add (M1_NM, 32) JW(0,0)<1> JW(0,0)<1;1,0> SW(0,0)<1;1,0>\n}\n" : "+rw"(junk) : "rw"(sw));
#else
                    __asm__ volatile("add (M1, 16) %0(0,0)<1> %0(0,0)<1;1,0> %1(0,0)<1;1,0>\n" : "+rw"(junk) : "rw"(sw));
#endif
#endif
#ifdef PROBE_NODPAS
                __asm__ volatile("" :: "rw"(b0), "rw"(b1), "rw"(AE(b, 0)), "rw"(AE(b, 1)));
#else
                p = MAD(as_short(AE(b, 0)), b0, p);
                p = MAD(as_short(AE(b, 1)), b1, p);
#endif
            }
#undef AE
            acc = p * (TOF((ushort)sc) * CODE_SCALE) + acc;
        }
    }
#ifdef PROBE_ALU
    __asm__ volatile("" :: "rw"(junk));
#endif
#else
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void bitcos_fp16_upcvt_gemv(const __global dt *A, const __global uint *B,
        const __global dt *S, const __global uint *SR, __global ct *C, EPI_ARGS,
        int M, int N, int K) {
    __local uint2 lut[256];
    build_lut(lut, GEMV_AP);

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
            const uint sc = intel_sub_group_block_read_us(
                    (const __global ushort *)(S + (size_t)(k / GS) * N + n0));
            ushort4 ar[SGM];
            for (int r = 0; r < SGM; ++r)
                ar[r] = (SGM == 1 || m0 + r < M)
                        ? intel_sub_group_block_read_us4(
                                  (const __global ushort *)(A + (size_t)(m0 + r) * K + k))
                        : (ushort4)0;
            const uint r0 = rank, r1 = r0 + popcount(bm[0]);
            rank = r1 + popcount(bm[1]);
            const uint w0 = r0 >> 5;
            const uint3 q = GATHER_SIGNS(off, w0);
#ifdef PFD
            // Bitmap PFD steps ahead; helps long K slices (few column tiles), hurts wide N.
            if (k + PFD * STEP < k_end)
                intel_sub_group_2d_block_prefetch_32b_2r16x1c((__global void *)B, N * 4, K / 32, N * 4,
                        (int2)(n0, (k + PFD * STEP) / 32));
#endif
            const uint sx = scale_operand(sc, GEMV_AP);
            acc_t p = GEMV_AP == AP_POST ? (acc_t)0.0f : acc;
#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                int8 b0, b1;
                unpack_block(lut, bm[ii], sign_window(q, w0, ii ? r1 : r0), sx, GEMV_AP, &b0, &b1);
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
                p = MAD(a0, b0, p);
                p = MAD(a1, b1, p);
            }
            acc = GEMV_AP == AP_POST ? p * TOF((ushort)sc) + acc : p;
        }
    }
#endif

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

// ---------------------------------------------------------------------------
// M-tiled GEMM for prefill (M > 8) on the same single BITCOS copy. A sub-group
// computes an MT_M x MT_N tile (MT_M % 8 == 0, MT_N % 16 == 0): per 64-k step
// and 16-column block it unpacks the two 32-row BITCOS blocks once (bitmap
// read, sign gather, LUT, scale) and reuses the four k16 B operands for all
// MT_M/8 DPAS row blocks. A work-group is WG_M x WG_N sub-groups; no K slicing,
// so SR is unused. A/C through 2D block I/O (zero-fill / clipped), any M.
#ifndef MT_M
#define MT_M 32
#endif
#ifndef MT_N
#define MT_N 16
#endif
#ifndef WG_M
#define WG_M 1
#endif
#ifndef WG_N
#define WG_N 4
#endif
#define MB (MT_M / 8)
#define NB (MT_N / 16)

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void bitcos_fp16_upcvt_gemm_mt(const __global dt *A, const __global uint *B,
        const __global dt *S, const __global uint *SR, __global ct *C, EPI_ARGS,
        int M, int N, int K) {
    __local uint2 lut[256];
    build_lut(lut, MT_AP);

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
            const uint sc = intel_sub_group_block_read_us(
                    (const __global ushort *)(S + (size_t)(k / GS) * N + n0 + 16 * j));
            const uint r0 = rank[j], r1 = r0 + popcount(bm[0]);
            rank[j] = r1 + popcount(bm[1]);
            const uint w0 = r0 >> 5;
            const uint3 q = GATHER_SIGNS(off[j], w0);
            const uint sx = scale_operand(sc, MT_AP);
#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                int8 b0, b1;
                unpack_block(lut, bm[ii], sign_window(q, w0, ii ? r1 : r0), sx, MT_AP, &b0, &b1);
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
