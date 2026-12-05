// MoE gate/up on native 1-bit (binary) experts x E4M3 scales, Xe3, fp16 activations, fp32 accumulation: the
// int1_fp8s_upcvt.cl weight layout and decode (one predicated sel per DPAS register), 1.0625 bits per weight.
//
//   Bg, Bu : uint [E, K/32, N] select masks per expert (int1_fp8s_upcvt.cl): word (kp, n0 + p) bit j =
//            weight(row 32 kp + 2p + (j & 1), column n0 + j / 2), bit 1 -> -1
//   Sg, Su : E4M3 step pairs per expert [E][ceil(K/256), N, 2] (common/e4m3.clh), value x SCALE_MUL
//
//   int1_fp8s_moe_gate_up        decode, one row per (token, expert slot):
//                                H[g, n] = silu(x_t . gate_e[:, n]) * (x_t . up_e[:, n]),  x_t = X[g / TOPK]
//   int1_fp8s_moe_gate_up_fused  prefill over expert row tiles (moe_route + moe_gather order): gate and up from one A
//                                tile, SiLU * up in the epilogue, H in sorted row order
// The down projection runs on bitcos_fp8s_moe_fused.cl (ternary) and reads the same H.
// Build: decode NSG_N, LS, U; prefill NUM_EXPERTS, MT_M, MT_N, WG_M, WG_N, 256 GRF. N % 16 == 0, K % 128 == 0.

#include "int1_fp8s_upcvt.cl"
#ifndef TOPK
#define TOPK 8
#endif
#include "moe_fp8s.clh"

inline float int1_moe_dot(const __global dt *A, const __global uint *B, const __global uchar *S,
        int N, int K, int n0, int s_begin, int s_end) {
    float acc = 0.0f;
    int s = s_begin;
    for (; s + U <= s_end; s += U) {
        uint w[U][WPS];
        uint sc[U];
        ushort8 ar[U][1];
#pragma unroll
        for (int u = 0; u < U; ++u) {
            load_b(B, N, K, n0, s + u, w[u]);
            sc[u] = SCALE_DT(S, N, K, n0, s + u);
            ar[u][0] = intel_sub_group_block_read_us8((const __global ushort *)(A + (s + u) * GS));
        }
#pragma unroll
        for (int u = 0; u < U; ++u) acc = step(acc, w[u], sc[u], ar[u]);
    }
    for (; s < s_end; ++s) {
        uint w[WPS];
        load_b(B, N, K, n0, s, w);
        const uint sc = SCALE_DT(S, N, K, n0, s);
        ushort8 ar[1];
        ar[0] = intel_sub_group_block_read_us8((const __global ushort *)(A + s * GS));
        acc = step(acc, w, sc, ar);
    }
    return acc;
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(SG_N * NSG_N * LS, 1, 1)))
__kernel void int1_fp8s_moe_gate_up(const __global int *ids, const __global dt *X,
        const __global uint *Bg, const __global uchar *Sg, const __global uint *Bu, const __global uchar *Su,
        __global dt *H, int N, int K) {
    FP8S_MOE_SPLIT
    const int g = get_group_id(1);
    const size_t e = (size_t)ids[g];
    float ag = 0.0f, au = 0.0f;
    if (n0 < N) {
        const __global dt *x = X + (size_t)(g / TOPK) * K;
        const size_t bo = e * (K / 32) * N, so = e * E4M3_S_BYTES(K, N);
        ag = int1_moe_dot(x, Bg + bo, Sg + so, N, K, n0, s_begin, s_end);
        au = int1_moe_dot(x, Bu + bo, Su + so, N, K, n0, s_begin, s_end);
    }
#if LS > 1
    __local float red_g[(LS - 1) * NSG_N * SG_N];
    __local float red_u[(LS - 1) * NSG_N * SG_N];
    fp8s_moe_reduce_ls(red_g, &ag, sgk, sgn, lane);
    if (!fp8s_moe_reduce_ls(red_u, &au, sgk, sgn, lane)) return;
#endif
    if (n0 >= N) return;
    ag *= SCALE_MUL;
    H[(size_t)g * N + n0 + lane] = TO_DT(ag * sigmoid_x(ag) * (au * SCALE_MUL));
}

#ifdef NUM_EXPERTS
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void int1_fp8s_moe_gate_up_fused(const __global int *meta, const __global dt *Xs,
        const __global uint *Bg_all, const __global uchar *Sg_all, const __global uint *Bu_all,
        const __global uchar *Su_all, __global dt *H_all, int N, int K) {
    FP8S_MOE_TILE
    const size_t bo = (size_t)e * (K / 32) * N, so = (size_t)e * E4M3_S_BYTES(K, N);
    const __global uint *Bg = Bg_all + bo, *Bu = Bu_all + bo;
    const __global uchar *Sg = Sg_all + so, *Su = Su_all + so;
    const __global dt *A = Xs + (size_t)row0 * K;

    float8 ag[MB][NB], au[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) ag[i][j] = au[i][j] = 0.0f;

    for (int s = 0; s < K / GS; ++s) {
        uint wg[NB][WPS], wu[NB][WPS];
        uint sg2[NB], su2[NB];
        for (int j = 0; j < NB; ++j) {
            intel_sub_group_2d_block_read_32b_4r16x1c((__global void *)Bg, N * 4, K / 32, N * 4,
                    (int2)(n0 + 16 * j, s * WPS), wg[j]);
            intel_sub_group_2d_block_read_32b_4r16x1c((__global void *)Bu, N * 4, K / 32, N * 4,
                    (int2)(n0 + 16 * j, s * WPS), wu[j]);
            sg2[j] = (uint)SCALE_DT(Sg, N, K, n0 + 16 * j, s) * 0x10001u;
            su2[j] = (uint)SCALE_DT(Su, N, K, n0 + 16 * j, s) * 0x10001u;
        }
#pragma unroll
        for (int c2 = 0; c2 < GS / AK; ++c2) {
            ushort a[MT_M / AR][AK / 16 * AR];
            for (int i = 0; i < MT_M / AR; ++i)
                A_READ((__global void *)A, K * 2, M, K * 2, (int2)(s * GS + AK * c2, m0 + AR * i), a[i]);
#pragma unroll
            for (int h = 0; h < AK / 16; ++h)
                for (int j = 0; j < NB; ++j) {
                    const int k16 = AK / 16 * c2 + h;
                    const int8 bg = dq_half(wg[j][k16 / 2], sg2[j], k16 % 2);
                    const int8 bu = dq_half(wu[j][k16 / 2], su2[j], k16 % 2);
                    for (int i = 0; i < MB; ++i) {
                        const short8 av = as_short8(vload8(0, &a[i / (AR / 8)][h * AR + 8 * (i % (AR / 8))]));
                        ag[i][j] = MAD(av, bg, ag[i][j]);
                        au[i][j] = MAD(av, bu, au[i][j]);
                    }
                }
        }
    }

    __global dt *Hs = H_all + (size_t)row0 * N;
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) {
            float8 v;
            for (int r = 0; r < 8; ++r) {
                const float g = ag[i][j][r] * SCALE_MUL;
                v[r] = g * sigmoid_x(g) * (au[i][j][r] * SCALE_MUL);
            }
            __asm__ volatile("" : "+rw"(v));  // keeps the fp16 cast out of the K loop (spills)
            epi_store8x16(Hs, 0, 0, M, N, m0 + 8 * i, n0 + 16 * j, v);
        }
}
#endif
