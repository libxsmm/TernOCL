// MoE expert GEMVs on the BITCOS x E4M3-scale decode of ../bitcos_fp8s_upcvt (FP8 mask LUT, scale applied
// in the FP8 domain, native hf8 -> hf convert): one launch covers every (token, expert) pair, the expert index
// comes from a device buffer.
//
//   ids  : int [G], G = T * TOPK; row g belongs to token g / TOPK
//   B*   : uint, the sign-interleaved BITCOS buffers of all experts back to back, expert e at word O*[e]
//          (a multiple of 16: the bitmap 2D reads need a 64 B aligned base)
//   S*   : E4M3, per expert step pairs [ceil(K/256), N, 2] (common/e4m3.clh)   SR* : uint [E, LS-1, N] slice ranks (unused for LS = 1)
//
//   bitcos_fp8s_moe_gate_up:  H[g, n] = silu(x_t . gate_e[:, n]) * (x_t . up_e[:, n]),  x_t = X[g / TOPK]
//   bitcos_fp8s_moe_down:     Y[g, n] = rw[g] * (H[g] . down_e[:, n])                    (fp32)
//   bitcos_fp8s_moe_reduce:   O[t, n] = sum_j Y[t * TOPK + j, n]
//   bitcos_fp8s_moe_down_sum: down + reduce in one launch (a work-group walks the TOPK experts of a token)
//
// Build with -DSIGN_IL, NSG_N and LS. Requires N % 16 == 0 and K % (64 * LS) == 0.

#ifndef TERNOCL_SELECT_KERNELS
#define TERNOCL_SELECT_KERNELS  // none of the dense kernels; all of this file's
#define BITCOS_FP8S_MOE_ALL
#endif
#include "bitcos_fp8s_upcvt.cl"

#ifndef SIGN_IL
#error "bitcos_fp8s_moe.cl: the expert buffers are sign-interleaved, build with -DSIGN_IL"
#endif
#ifndef TOPK
#define TOPK 8
#endif
// per-tensor power of two applied to the fp32 result (scales stored as E4M3 value / SCALE_MUL); 1 = none
#ifndef SCALE_MUL
#define SCALE_MUL 1.0f
#endif

// sum over this sub-group's K slice of A[0:K] . B[:, n0 + lane] (scaled); n0 < N
inline float bc_dot(__local const uint *lut, const __global dt *Arow, const __global uint *B,
        const __global uchar *S, const __global uint *SR, int N, int K, int n0, int sgk) {
    const int lane = get_sub_group_local_id();
    const int kslice = K / LS;
    const int k_begin = sgk * kslice, k_end = k_begin + kslice;
    const size_t bw = (size_t)(K / 32) * N;
    const __global uint *signs = B + bw + N;
    const uint off = B[bw + n0 + lane];
    uint rank = (LS > 1 && sgk > 0) ? SR[(size_t)(sgk - 1) * N + n0 + lane] : 0u;
    float acc = 0.0f;
    for (int k = k_begin; k < k_end; k += STEP) {
        uint bm[2];
        intel_sub_group_2d_block_read_32b_2r16x1c((__global void *)B, N * 4, K / 32, N * 4, (int2)(n0, k / 32), bm);
        const ushort sw = scale_operand(e4m3_byte(S, N, n0, k / GS));
        const ushort4 ar = intel_sub_group_block_read_us4((const __global ushort *)(Arow + k));
        const uint r0 = rank, r1 = r0 + popcount(bm[0]);
        rank = r1 + popcount(bm[1]);
        const uint w0 = r0 >> 5;
        const uint3 q = GATHER_SIGNS(off, w0);
#pragma unroll
        for (int ii = 0; ii < 2; ++ii) {
            int8 b0, b1;
            unpack_block(lut, bm[ii], sign_window(q, w0, ii ? r1 : r0), sw, &b0, &b1);
            acc = MAD(as_short(ar[2 * ii]), b0, acc);
            acc = MAD(as_short(ar[2 * ii + 1]), b1, acc);
        }
    }
    return acc;
}

inline bool bc_reduce_ls(__local float *red, float *acc, int sgk, int sgn, int lane) {
#if LS > 1
    if (sgk > 0) red[((sgk - 1) * NSG_N + sgn) * 16 + lane] = *acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sgk > 0) return false;
    for (int j = 0; j < LS - 1; ++j) *acc += red[(j * NSG_N + sgn) * 16 + lane];
#endif
    return true;
}

#define BC_PROLOGUE                                         \
    __local uint lut[256];                                  \
    build_lut(lut);                                         \
    const int lane = get_sub_group_local_id();              \
    const int sg = get_sub_group_id();                      \
    const int sgn = sg % NSG_N;                             \
    const int sgk = sg / NSG_N;                             \
    const int n0 = (get_group_id(0) * NSG_N + sgn) * 16;    \
    const int nsteps = K / GS;

#if defined(BITCOS_FP8S_MOE_ALL) || defined(TERNOCL_KERNEL_BITCOS_FP8S_MOE_GATE_UP)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void bitcos_fp8s_moe_gate_up(const __global int *ids, const __global dt *X,
        const __global uint *Bg, const __global uint *Og, const __global uchar *Sg, const __global uint *SRg,
        const __global uint *Bu, const __global uint *Ou, const __global uchar *Su, const __global uint *SRu,
        __global dt *H, int N, int K) {
    BC_PROLOGUE
    const int g = get_group_id(1);
    const int e = ids[g];
    float ag = 0.0f, au = 0.0f;
    if (n0 < N) {
        const __global dt *x = X + (size_t)(g / TOPK) * K;
        const size_t so = (size_t)e * E4M3_S_BYTES(K, N), ro = (size_t)e * (LS - 1) * N;
        ag = bc_dot(lut, x, Bg + Og[e], Sg + so, SRg + ro, N, K, n0, sgk);
        au = bc_dot(lut, x, Bu + Ou[e], Su + so, SRu + ro, N, K, n0, sgk);
    }
#if LS > 1
    __local float red_g[(LS - 1) * NSG_N * 16];
    __local float red_u[(LS - 1) * NSG_N * 16];
    bc_reduce_ls(red_g, &ag, sgk, sgn, lane);
    if (!bc_reduce_ls(red_u, &au, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    ag *= SCALE_MUL;
    H[(size_t)g * N + n0 + lane] = TO_DT(ag * sigmoid_x(ag) * (au * SCALE_MUL));
}
#endif

#if defined(BITCOS_FP8S_MOE_ALL) || defined(TERNOCL_KERNEL_BITCOS_FP8S_MOE_DOWN)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void bitcos_fp8s_moe_down(const __global int *ids, const __global dt *H, const __global dt *RW,
        const __global uint *B, const __global uint *O, const __global uchar *S, const __global uint *SR,
        __global float *Y, int N, int K) {
    BC_PROLOGUE
    const int g = get_group_id(1);
    const int e = ids[g];
    float acc = 0.0f;
    if (n0 < N)
        acc = bc_dot(lut, H + (size_t)g * K, B + O[e], S + (size_t)e * E4M3_S_BYTES(K, N), SR + (size_t)e * (LS - 1) * N,
                N, K, n0, sgk);
#if LS > 1
    __local float red[(LS - 1) * NSG_N * 16];
    if (!bc_reduce_ls(red, &acc, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    Y[(size_t)g * N + n0 + lane] = acc * (SCALE_MUL * TOF(RW[g]));
}
#endif

#if defined(BITCOS_FP8S_MOE_ALL) || defined(TERNOCL_KERNEL_BITCOS_FP8S_MOE_REDUCE)
__kernel void bitcos_fp8s_moe_reduce(const __global float *Y, __global dt *O, int N) {
    const int n = get_global_id(0);
    const int t = get_global_id(1);
    if (n >= N) return;
    float s = 0.0f;
    for (int j = 0; j < TOPK; ++j) s += Y[((size_t)t * TOPK + j) * N + n];
    O[(size_t)t * N + n] = TO_DT(s);
}
#endif

#if defined(BITCOS_FP8S_MOE_ALL) || defined(TERNOCL_KERNEL_BITCOS_FP8S_MOE_DOWN_SUM)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * NSG_N * LS, 1, 1)))
__kernel void bitcos_fp8s_moe_down_sum(const __global int *ids, const __global dt *H, const __global dt *RW,
        const __global uint *B, const __global uint *O, const __global uchar *S, const __global uint *SR,
        __global dt *Out, int N, int K) {
    BC_PROLOGUE
    const int t = get_group_id(1);
    float acc = 0.0f;
    if (n0 < N)
        for (int j = 0; j < TOPK; ++j) {
            const int g = t * TOPK + j;
            const int e = ids[g];
            acc += TOF(RW[g]) * bc_dot(lut, H + (size_t)g * K, B + O[e], S + (size_t)e * E4M3_S_BYTES(K, N),
                    SR + (size_t)e * (LS - 1) * N, N, K, n0, sgk);
        }
#if LS > 1
    __local float red[(LS - 1) * NSG_N * 16];
    if (!bc_reduce_ls(red, &acc, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    Out[(size_t)t * N + n0 + lane] = TO_DT(acc * SCALE_MUL);
}
#endif
