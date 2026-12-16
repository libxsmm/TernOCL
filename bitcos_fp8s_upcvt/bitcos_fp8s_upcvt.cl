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
#ifndef BC_COPIES
#define BC_COPIES 1
#endif
#if BC_COPIES < 1 || BC_COPIES > 16 || (BC_COPIES & (BC_COPIES - 1))
#error BC_COPIES must be a power of two from 1 to 16
#endif
inline void build_lut(__local uint *lut, uint entry_mask) {
    for (int idx = get_local_id(0); idx < 256; idx += get_local_size(0)) {
        const uint m = (uint)idx >> 4, s = (uint)idx & 15u;
        uint v = 0, r = 0;
        for (int i = 0; i < 4; ++i) {
            const uint p = (m >> i) & 1u;
            v |= (p ? (((s >> r) & 1u) ? 0xffu : 0x7fu) : 0u) << (8 * i);
            r += p;
        }
    #ifdef BC_SHIFT_KEY
        const uint key = (s << 4) | m;
    #else
        const uint key = idx;
    #endif
        for (int copy = 0; copy < BC_COPIES; ++copy) lut[key * BC_COPIES + copy] = v & entry_mask;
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
#ifdef BC_SHIFT_KEY
    uint window = w;
#endif
#pragma unroll
    for (int g = 0; g < 8; ++g) {
#ifdef BC_SHIFT_KEY
        const uint prefix = bmp << (28 - 4 * g);
        const uint key = ((window << 4) | (prefix >> 28)) & 255u;
        e[g] = lut[key * BC_COPIES + get_sub_group_local_id() % BC_COPIES];
        if (g < 7) window = w >> popcount(prefix);
#else
        const uint m4 = (bmp >> (4 * g)) & 15u;
    #ifdef BITCOS_PREFIX
        const uint rank = popcount(bmp & ((1u << (4 * g)) - 1u));
        e[g] = lut[((m4 << 4) | ((w >> rank) & 15u)) * BC_COPIES + get_sub_group_local_id() % BC_COPIES];
    #else
        e[g] = lut[((m4 << 4) | (w & 15u)) * BC_COPIES + get_sub_group_local_id() % BC_COPIES];
        w >>= popcount(m4);
    #endif
#endif
    }
    *b0 = cvt4((uint4)(e[0], e[1], e[2], e[3]), sw);
    *b1 = cvt4((uint4)(e[4], e[5], e[6], e[7]), sw);
}

#ifdef BC_FP8_A
#if defined(BC_HALF_TABLE) || defined(BITCOS_SHFL) || defined(FIXED_BYTES) || defined(BC_DUAL_ACC) || defined(BC_SHIFT_KEY) || BC_COPIES != 1 || SGM != 1
#error BC_FP8_A requires single-row BITCOS with the standard byte-mask LUT
#endif
inline uint2 paired_counts(uint2 bits) {
    uint2 counts;
    __asm__("cbit (M1_NM, 32) %0(0,0)<1> %1(0,0)<1;1,0>\n"
            : "=rw"(counts) : "rw"(bits));
    return counts;
}

inline uint2 paired_rotate(uint2 bits, uint2 ranks) {
    uint2 result;
    __asm__("ror (M1_NM, 32) %0(0,0)<1> %1(0,0)<1;1,0> %2(0,0)<1;1,0>\n"
            : "=rw"(result) : "rw"(bits), "rw"(ranks));
    return result;
}

inline float fp8_dot32(ushort activation, uint8 weights, float accum) {
    __asm__("{\n"
            ".decl PackedB v_type=G type=ud num_elts=128 align=GRF alias=<%1,0>\n"
            ".decl PackedA v_type=G type=ud num_elts=8 align=GRF alias=<%2,0>\n"
            "dpas.hf8.hf8.8.1 (M1_NM, 16) %0.0 %0.0 PackedB.0 PackedA(0,0)\n}\n"
            : "+rw"(accum) : "rw"(weights), "rw"(activation));
    return accum;
}
#endif

inline ushort scale_operand(uchar s) { return (ushort)(((uint)s | 0x80u) * 0x0101u); }

#ifdef BITCOS_SHFL
inline uint register_mask_lut() {
    const uint index = get_sub_group_local_id();
#ifdef FIXED_BYTES
    const uint low = index % 3u == 1 ? 0u : (index % 3u == 0 ? 255u : 127u);
    const uint high = index / 3u == 1 ? 0u : (index / 3u == 0 ? 255u : 127u);
#else
    const uint first = index & 1u;
    const uint low = first ? (index & 4u ? 255u : 127u) : 0u;
    const uint high = index & 2u ? (index & (4u << first) ? 255u : 127u) : 0u;
#endif
    return (low | (high << 8)) * 0x10001u;
}

inline int8 shuffle_scaled16(uint table, uint keys, ushort scale) {
    uint4 masks;
    __asm__("{\n"
        ".decl Out v_type=G type=ud num_elts=64 align=GRF alias=<%0,0>\n"
        ".decl LUT v_type=G type=ud num_elts=16 align=GRF alias=<%1,0>\n"
        ".decl Index v_type=G type=ub num_elts=64 align=GRF alias=<%2,0>\n"
        "shfl_idx4 (M1_NM, 16) Out.0 LUT(0,0)<1;1,0> Index(0,0)<4;1,0>\n"
        "shfl_idx4 (M1_NM, 16) Out.64 LUT(0,0)<1;1,0> Index(0,1)<4;1,0>\n"
        "shfl_idx4 (M1_NM, 16) Out.128 LUT(0,0)<1;1,0> Index(0,2)<4;1,0>\n"
        "shfl_idx4 (M1_NM, 16) Out.192 LUT(0,0)<1;1,0> Index(0,3)<4;1,0>\n"
        "}\n" : "=rw"(masks) : "rw"(table), "rw"(keys));
    return cvt4(masks, scale);
}

inline int8 lookup_scaled16(uint table, uint bitmap, uint signs, ushort scale) {
    uint keys = bitmap & 65535u;
    keys = (keys | (keys << 8)) & 0x00ff00ffu;
    keys = (keys | (keys << 4)) & 0x0f0f0f0fu;
    keys = (keys | (keys << 2)) & 0x33333333u;
#pragma unroll
    for (int pair = 0; pair < 8; ++pair) {
        const uint rank = popcount(bitmap & ((1u << (2 * pair)) - 1u));
        keys |= ((signs >> rank) & 3u) << (4 * pair + 2);
    }
    return shuffle_scaled16(table, keys, scale);
}
#endif

#if !defined(TERNOCL_SELECT_KERNELS) || defined(TERNOCL_KERNEL_BITCOS_FP8S_UPCVT_GEMV)
#ifdef BC_HALF_TABLE
inline void build_half_table(__local uint2 *table) {
    for (uint key = get_local_id(0); key < 256; key += get_local_size(0)) {
        uint signs = key >> 4;
        ushort4 values = 0;
#pragma unroll
        for (int digit = 0; digit < 4; ++digit) {
            const uint present = (key >> digit) & 1u;
            values[digit] = present ? (0x3c00u | ((signs & 1u) << 15)) : 0u;
            signs >>= present;
        }
        for (int copy = 0; copy < BC_COPIES; ++copy) table[key * BC_COPIES + copy] = as_uint2(values);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

inline int8 half_operand(__local const uint2 *table, uint mask, uint signs) {
    int8 operand;
#pragma unroll
    for (int group = 0; group < 4; ++group) {
        const uint rank = popcount(mask & ((1u << (4 * group)) - 1u));
        const uint key = ((mask >> (4 * group)) & 15u) | (((signs >> rank) & 15u) << 4);
        const uint2 entry = table[key * BC_COPIES + get_sub_group_local_id() % BC_COPIES];
        operand[2 * group] = entry.x;
        operand[2 * group + 1] = entry.y;
    }
    return operand;
}
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void bitcos_fp8s_upcvt_gemv(const __global dt *A, const __global uint *B,
        const __global uchar *S, const __global uint *SR, __global ct *C, EPI_ARGS,
        int M, int N, int K) {
#ifdef TRITS128
    __local uint trits[256];
    for (uint index = get_local_id(0); index < 81; index += get_local_size(0)) {
        uint code = index, decoded = 0;
#pragma unroll
        for (int digit = 0; digit < 4; ++digit) {
            decoded |= (code % 3u == 1 ? 0u : code % 3u == 0 ? 0xb8u : 0x38u) << (digit * 8);
            code /= 3u;
        }
        trits[index] = trits[index + 84] = trits[index + 168] = decoded;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#elif FIXED_BYTES == 13 || FIXED_BYTES == 14
    __local uint fixed_lut[FIXED_BYTES == 13 ? 243 : 81];
    for (uint index = get_local_id(0); index < (FIXED_BYTES == 13 ? 243 : 81); index += get_local_size(0)) {
        uint code = index, masks = 0;
#pragma unroll
        for (int digit = 0; digit < 4; ++digit) {
            masks |= (code % 3u == 1 ? 0u : code % 3u == 0 ? 255u : 127u) << (digit * 8);
            code /= 3u;
        }
        fixed_lut[index] = masks;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#elif defined(BC_HALF_TABLE)
    __local uint2 half_table[256 * BC_COPIES];
    build_half_table(half_table);
#elif defined(BITCOS_SHFL)
    const uint table = register_mask_lut();
#else
    __local uint lut[256 * BC_COPIES];
#ifdef BC_FP8_A
    build_lut(lut, 0xb8b8b8b8u);
#else
    build_lut(lut, 0xffffffffu);
#endif
#endif

    const int lane = get_sub_group_local_id();
    const int sg = get_sub_group_id();
    const int sgn = sg % NSG_N;
    const int sgk = sg / NSG_N;
    const int n0 = (get_group_id(0) * NSG_N + sgn) * 16;
    const int m0 = get_group_id(1) * SGM;
    const int kslice = K / LS;
    const int k_begin = sgk * kslice, k_end = k_begin + kslice;

    acc_t acc = 0.0f;
#ifdef BC_DUAL_ACC
    acc_t alternate = 0.0f;
#endif
#ifdef TRITS128
    if (n0 < N) {
        for (int k = k_begin; k < k_end; k += GS) {
            uint words[8];
#ifdef TRIT_TILE
            const __global uint *tile = B + ((size_t)(k / GS) * N + n0) * 7;
            const int pitch = 64;
#else
            const __global uint *tile = B + (size_t)(k / GS) * N * 7 + n0;
            const int pitch = N * 4;
#endif
            intel_sub_group_2d_block_read_32b_4r16x1c((__global void *)tile, 64, 7, pitch, (int2)(0, 0), words);
            intel_sub_group_2d_block_read_32b_4r16x1c((__global void *)tile, 64, 7, pitch, (int2)(0, 4), words + 4);
            const ushort4 activations = intel_sub_group_block_read_us4(A + k / 2);
            uint8 weights[4];
#pragma unroll
            for (int word = 0; word < 6; ++word) {
                const uchar4 keys = as_uchar4(words[word]);
#pragma unroll
                for (int slot = 0; slot < 4; ++slot)
                    weights[word / 2][(word % 2) * 4 + slot] = trits[keys[slot]];
                const uint half_codes = (words[word] >> 1) & 0x7f7f7f7fu;
                const uint present = (half_codes + 0x56565656u) & 0x80808080u;
                const uint negative = (half_codes + 0x2c2c2c2cu) & 0x80808080u;
                const uint tail = negative | ((present >> 1) - (present >> 4));
                weights[3][word + 2] = tail;
            }
            weights[3].s0 = trits[words[6] & 255u];
            weights[3].s1 = trits[(words[6] >> 8) & 255u];
            float partial;
            __asm__("{\n"
                    ".decl Act v_type=G type=ud num_elts=32 align=GRF alias=<%5,0>\n"
                    "dpas.hf8.hf8.8.1 (M1_NM, 16) %0.0 %%null.0 %1.0 Act(0,0)\n"
                    "dpas.hf8.hf8.8.1 (M1_NM, 16) %0.0 %0.0 %2.0 Act(0,8)\n"
                    "dpas.hf8.hf8.8.1 (M1_NM, 16) %0.0 %0.0 %3.0 Act(1,0)\n"
                    "dpas.hf8.hf8.8.1 (M1_NM, 16) %0.0 %0.0 %4.0 Act(1,8)\n}\n"
                    : "=rw"(partial) : "rw"(weights[0]), "rw"(weights[1]), "rw"(weights[2]), "rw"(weights[3]), "rw"(activations));
            acc = fma(partial, convert_float(as_half(as_ushort2(words[6]).y)), acc);
        }
    }
#elif defined(FIXED_BYTES)
    if (n0 < N) {
        for (int k = k_begin; k < k_end; k += STEP) {
            const ushort sw = scale_operand(e4m3_byte(S, N, n0, k / GS));
            const ushort4 ar = intel_sub_group_block_read_us4(A + k);
            uint words[4];
#if FIXED_BYTES == 16
            intel_sub_group_2d_block_read_32b_4r16x1c((__global void *)B, N * 4, K / 16, N * 4,
                    (int2)(n0, k / 16), words);
#else
#pragma unroll
            for (int word = 0; word < 3; ++word)
                words[word] = B[((size_t)(k / 64) * 3 + word) * N + n0 + lane];
#if FIXED_BYTES == 13
            const __global uchar *tail = (const __global uchar *)(B + (size_t)(K / 64) * 3 * N);
            words[3] = tail[(size_t)(k / 64) * N + n0 + lane];
#pragma unroll
            for (int part = 0; part < 3; ++part) {
                const uint packed = words[part];
                const uint even = (((packed & 0x00ff00ffu) * 203u) >> 14) & 0x00030003u;
                const uint odd = ((((packed >> 8) & 0x00ff00ffu) * 203u) >> 14) & 0x00030003u;
                const uint pairs = even + 3u * odd;
                const uint code = (pairs & 15u) + 9u * (pairs >> 16);
                words[3] |= code << (8 * (part + 1));
            }
#else
            words[3] = B[((size_t)(K / 64) * 3 + k / 128) * N + n0 + lane] >> ((k % 128) / 4);
#endif
#endif
#pragma unroll
            for (int part = 0; part < 4; ++part) {
#if FIXED_BYTES == 13
                const uchar4 indices = as_uchar4(words[part]);
                uint4 masks;
#pragma unroll
                for (int group = 0; group < 4; ++group) masks[group] = fixed_lut[indices[group]];
#elif FIXED_BYTES == 16
                const uint keys = words[part];
#else
                uint4 masks;
#pragma unroll
                for (int group = 0; group < 4; ++group) {
                    const int shift = (4 * part + group) * 7;
                    uint code = words[shift / 32] >> (shift % 32);
                    if (shift % 32 > 25) code |= words[shift / 32 + 1] << (32 - shift % 32);
                    code &= 127u;
                    masks[group] = fixed_lut[code];
                }
#endif
#if FIXED_BYTES == 16
                acc = MAD(as_short(ar[part]), shuffle_scaled16(table, keys, sw), acc);
#else
                acc = MAD(as_short(ar[part]), cvt4(masks, sw), acc);
#endif
            }
        }
    }
#else
    const size_t bw = (size_t)(K / 32) * N;
    const __global uint *signs = B + bw + N;
    const uint off = n0 < N ? B[bw + n0 + lane] : 0u;
    uint rank = (LS > 1 && sgk > 0 && n0 < N) ? SR[(size_t)(sgk - 1) * N + n0 + lane] : 0u;

    if (n0 < N) {
        for (int k = k_begin; k < k_end; k += STEP) {
            uint bm[2];
            intel_sub_group_2d_block_read_32b_2r16x1c((__global void *)B, N * 4, K / 32, N * 4,
                    (int2)(n0, k / 32), bm);
            #ifdef BC_FP8_A
                    const uint sw = e4m3_byte(S, N, n0, k / GS);
                    const ushort2 packed_a = intel_sub_group_block_read_us2(A + k / 2);
                    const uint2 bitmap = (uint2)(bm[0], bm[1]);
                    const uint2 counts = paired_counts(bitmap);
                    const uint r0 = rank, r1 = r0 + counts.x;
                    rank = r1 + counts.y;
            #else
            const ushort sw = scale_operand(e4m3_byte(S, N, n0, k / GS));
            ushort4 ar[SGM];
            for (int r = 0; r < SGM; ++r)
                ar[r] = (SGM == 1 || m0 + r < M)
                        ? intel_sub_group_block_read_us4((const __global ushort *)(A + (size_t)(m0 + r) * K + k))
                        : (ushort4)0;
            const uint r0 = rank, r1 = r0 + popcount(bm[0]);
            rank = r1 + popcount(bm[1]);
#endif
            const uint w0 = r0 >> 5;
            const uint3 q = GATHER_SIGNS(off, w0);
#ifdef BC_FP8_A
            uint8 lower_masks, upper_masks;
            const uint2 windows = rotate((uint2)(sign_window(q, w0, r0), sign_window(q, w0, r1)), (uint2)2u);
#pragma unroll
            for (int digit = 0; digit < 8; ++digit) {
                uint2 aligned = windows;
                if (digit) {
                    const uint2 ranks = paired_counts(bitmap & ((1u << (4 * digit)) - 1u));
                    aligned = paired_rotate(windows, ranks);
                }
                const uint2 presence = rotate(bitmap, (uint2)(6u - 4u * digit));
                const uint2 address = (presence & 0x3c0u) | (aligned & 0x3cu);
                lower_masks[digit] = *(__local const uint *)((__local const uchar *)lut + address.x);
                upper_masks[digit] = *(__local const uint *)((__local const uchar *)lut + address.y);
            }
            float partial = fp8_dot32(packed_a.x, lower_masks, 0.0f);
            partial = fp8_dot32(packed_a.y, upper_masks, partial);
            acc = fma(partial, e4m3_to_float(sw), acc);
#else
#ifdef BC_HALF_TABLE
            acc_t sum = 0.0f;
#endif
#pragma unroll
            for (int ii = 0; ii < 2; ++ii) {
                int8 b0, b1;
#ifdef BC_HALF_TABLE
                const uint window = sign_window(q, w0, ii ? r1 : r0);
                b0 = half_operand(half_table, bm[ii], window);
                b1 = half_operand(half_table, bm[ii] >> 16, window >> popcount(bm[ii] & 65535u));
#elif defined(BITCOS_SHFL)
                const uint window = sign_window(q, w0, ii ? r1 : r0);
                b0 = lookup_scaled16(table, bm[ii], window, sw);
                b1 = lookup_scaled16(table, bm[ii] >> 16, window >> popcount(bm[ii] & 65535u), sw);
#else
                unpack_block(lut, bm[ii], sign_window(q, w0, ii ? r1 : r0), sw, &b0, &b1);
#endif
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
#ifdef BC_HALF_TABLE
                sum = MAD(a0, b0, sum);
                sum = MAD(a1, b1, sum);
#else
                acc = MAD(a0, b0, acc);
#ifdef BC_DUAL_ACC
                alternate = MAD(a1, b1, alternate);
#else
                acc = MAD(a1, b1, acc);
#endif
#endif
            }
#ifdef BC_HALF_TABLE
            acc += sum * (e4m3_to_float_div256(sw & 127u) * 256.0f);
#endif
#endif
        }
    }

#endif
#ifdef BC_DUAL_ACC
    acc += alternate;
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
    __local uint lut[256 * BC_COPIES];
    build_lut(lut, 0xffffffffu);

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
