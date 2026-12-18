// Bonsai 2 27B prefill megakernel: the whole prompt (all 64 layers) in one persistent launch.
// G = 32 work-groups x 512 work-items at 256 GRF (one per Xe core), grid barriers between phases.
// GEMMs: TernOCL int2 x int8 DPAS (int2_int8_gemm_mt, QMODE 0 math) as a device function on
// 32 x 16 sub-group tiles, residual adds fused into the store; activations are quantized to int8
// per (row, 128-group) right where the row phases produce them.
#ifndef PM_ROW_ATTR
#ifdef PM_ROW_NOINLINE
#define PM_ROW_ATTR __attribute__((noinline))
#else
#define PM_ROW_ATTR inline
#endif
#endif
#include "prefill.cl"
#include "pm.h"

#define LDSA(M) (((M) + 31) & ~31)
#define PF_MAXR 512 /* rows of the host part buffer (PF_MAX) */
#define QEPS 1.1920928955078125e-07f /* FLT_EPSILON, TernOCL quant_a */
#define PM_POOL 27300
#define PGF(p) ((__global float *)(p))

#include "pm_gemm.clh"

// int8 A row (from the fp16 activation in SLM) + its per-128-group scales, as TernOCL quant_a
PM_ROW_ATTR void pm_quant_row(const __local half *act, int K, int t, int M, __global char *Aq, __global ushort *SA) {
    const int lane = get_sub_group_local_id();
    for (int g = get_sub_group_id(); g < K / 128; g += NSG) {
        const float8 a = convert_float8(vload8(0, act + g * 128 + lane * 8));
        const float8 f = fabs(a);
        float mx = fmax(fmax(fmax(f.s0, f.s1), fmax(f.s2, f.s3)), fmax(fmax(f.s4, f.s5), fmax(f.s6, f.s7)));
        mx = sub_group_reduce_max(mx);
        const half sh = convert_half(127.0f / fmax(mx, QEPS));
        if (lane == 0) SA[(size_t)g * LDSA(M) + t] = as_ushort(sh);
        vstore8(convert_char8_sat_rte(a * convert_float(sh)), 0, Aq + (size_t)t * K + g * 128 + lane * 8);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// ---------------------------------------------------------------- row phases (one work-group per token)
PM_ROW_ATTR void pm_embed(const __global model_t *Mp, const __global uint *toks, __global float *X, int t,
                     __local float *stg) {
    const int lid = get_local_id(0), lane = get_sub_group_local_id();
    const __global uchar *row = (const __global uchar *)Mp->tok_embd + (size_t)toks[t] * PQ2_ROW_BYTES;
    const __global float *sign5120 = CF32(Mp->sign5120);
    for (int e = lid; e < E_DIM; e += WG) {
        const __global uchar *blk = row + (e >> 7) * 34;
        const int off = e & 127;
        const int code = (blk[2 + (off >> 2)] >> (2 * (off & 3))) & 3;
        stg[PADX(e)] = (float)(code - 1) * vload_half(0, (const __global half *)blk);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int b = get_sub_group_id(); b < E_DIM / 1024; b += NSG) {
        float v[64];
#pragma unroll
        for (int m = 0; m < 64; ++m) v[m] = stg[PADX(b * 1024 + m * 16 + lane)];
        fwht1024(v);
#pragma unroll
        for (int m = 0; m < 64; ++m) {
            const int e = b * 1024 + m * 16 + lane;
            X[(size_t)t * E_DIM + e] = v[m] * (1.0f / 32.0f) * sign5120[e];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// X[t] += the np split-K partial rows (same work-group reads X[t] next)
PM_ROW_ATTR void pm_fold_row(__global float *X, const __global float *part, int np, int t, int M) {
    if (np == 0) return;
    for (int k = get_local_id(0); k < E_DIM; k += WG) {
        float v = X[(size_t)t * E_DIM + k];
        for (int p = 0; p < np; ++p) v += part[((size_t)p * M + t) * E_DIM + k];
        X[(size_t)t * E_DIM + k] = v;
    }
    barrier(CLK_GLOBAL_MEM_FENCE);
}

PM_ROW_ATTR void pm_norm_row(const __global float *X, const __global float *ws, __global half *XS, int t, int M,
                        __global char *Aq, __global ushort *SA, __local float *pool) {
    __local float *stg = pool, *psum = pool + 27200;
    __local half *act = (__local half *)(pool + 18496);
    const float rinv = stage_norm(stg, psum, X + (size_t)t * E_DIM, ws);
    if (XS) {
        for (int k = get_local_id(0); k < E_DIM; k += WG) XS[(size_t)t * E_DIM + k] = convert_half(stg[PADX(k)] * rinv);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    fwht_blocks(act, stg, E_DIM / 1024, rinv);
    pm_quant_row(act, E_DIM, t, M, Aq, SA);
}

// alpha|beta for 8 rows x 16 columns: the work-group's sub-groups split K, reduce through SLM
PM_ROW_ATTR void pm_ab(const __global half *XS, const __global half *Wab, int M, __global float *ab, int task,
                  __local float *pool) {
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int cb = task % 6, rb = task / 6;
    const __global uint *wr = (const __global uint *)(Wab + (size_t)(cb * 16 + lane) * E_DIM);
    float8 acc = 0.0f;
    for (int k0 = sg * (E_DIM / NSG); k0 < (sg + 1) * (E_DIM / NSG); k0 += 16) {
        ushort a[8];
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)XS, E_DIM * 2, M, E_DIM * 2, (int2)(k0, rb * 8), a);
        acc = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, a)), as_int8(vload8(0, wr + k0 / 2)), acc);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) pool[(sg * 8 + r) * 16 + lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < 8) {
        float v = 0.0f;
        for (int j = 0; j < NSG; ++j) v += pool[(j * 8 + sg) * 16 + lane];
        const int m = rb * 8 + sg;
        if (m < M) ab[m * 96 + cb * 16 + lane] = v;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

PM_ROW_ATTR void pm_gdn_prep(const __global layer_t *L, const __global pm_t *P, int M, int t, __local float *pool) {
    const int lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const __global float *out1 = PGF(P->out1), *convw = CF32(L->conv_w);
    __global float *nst = F32(L->conv_state) + (M & 1) * 3 * QKV_DIM;
    __global float *Vv = PGF(P->Vv), *QK = PGF(P->QK), *DB = PGF(P->DB);
    const __global float *ab = PGF(P->ab);
    for (int c = lid; c < QKV_DIM; c += WG) {
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = t - 3 + i >= 0 ? out1[(size_t)(t - 3 + i) * 16384 + c] : 0.0f;
        const float4 w4 = vload4(c, convw);
        const float y = mk_silu(w4.x * x[0] + w4.y * x[1] + w4.z * x[2] + w4.w * x[3]);
        if (c < 2 * KEY_DIM) pool[c] = y;
        else Vv[(size_t)t * VAL_DIM + c - 2 * KEY_DIM] = y;
        if (t == M - 1) nst[c] = x[1], nst[QKV_DIM + c] = x[2], nst[2 * QKV_DIM + c] = x[3];
    }
    if (lid < N_HV) {
        const int h = lid;
        const float a = ab[t * 96 + h] + CF32(L->dt_bias)[h];
        const float sp = a > 20.0f ? a : log1p(exp(a));
        DB[t * 96 + h] = exp(sp * CF32(L->ssm_a)[h]);
        DB[t * 96 + 48 + h] = mk_sigmoid(ab[t * 96 + 48 + h]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int hh = sg; hh < 2 * N_HK; hh += NSG) {
        float v[8], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = pool[hh * 128 + i * 16 + lane], ss += v[i] * v[i];
        const float sc = rsqrt(sub_group_reduce_add(ss) + EPS) * (hh < N_HK ? 0.08838834764831845f : 1.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) QK[((size_t)t * 2 * N_HK + hh) * 128 + i * 16 + lane] = v[i] * sc;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

// one sub-group = PM_GC state columns of one v-head over the whole prompt (as pf_gdn_scan)
#define PM_GC 8
PM_ROW_ATTR void pm_gdn_scan(const __global layer_t *L, const __global pm_t *P, int M, int task) {
    const int lane = get_sub_group_local_id();
    const int h = task / (128 / PM_GC), v0 = (task % (128 / PM_GC)) * PM_GC, kh = h % N_HK;
    const __global float *QK = PGF(P->QK), *Vv = PGF(P->Vv), *DB = PGF(P->DB);
    __global float *o = PGF(P->O);
    __global float *Sp = F32(L->state) + (size_t)h * 128 * 128 + v0;
    float8 S[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) S[i] = vload8(0, Sp + (size_t)(lane + 16 * i) * 128);
    for (int t = 0; t < M; ++t) {
        const float dec = DB[t * 96 + h], beta = DB[t * 96 + 48 + h];
        const __global float *qr = QK + ((size_t)t * 2 * N_HK + kh) * 128, *kr = qr + N_HK * 128;
        float kk[8], qq[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) kk[i] = kr[lane + 16 * i], qq[i] = qr[lane + 16 * i];
        const float8 vc = vload8(0, Vv + (size_t)t * VAL_DIM + h * 128 + v0);
        float8 kv = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) S[i] *= dec, kv += S[i] * kk[i];
        float8 d;
#pragma unroll
        for (int c = 0; c < 8; ++c) d[c] = (vc[c] - sub_group_reduce_add(kv[c])) * beta;
        float8 ov = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) S[i] += kk[i] * d, ov += S[i] * qq[i];
        float8 oc;
#pragma unroll
        for (int c = 0; c < 8; ++c) oc[c] = sub_group_reduce_add(ov[c]);
        if (lane == 0) vstore8(oc, 0, o + (size_t)t * VAL_DIM + h * 128 + v0);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) vstore8(S[i], 0, Sp + (size_t)(lane + 16 * i) * 128);
}

PM_ROW_ATTR void pm_gdn_out(const __global model_t *Mp, const __global layer_t *L, const __global pm_t *P, int M, int t,
                       __local float *pool) {
    const int lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    __local float *stg = pool, *rinv = pool + 27200;
    __local half *act = (__local half *)(pool + 18496);
    const __global float *o_gdn = PGF(P->O) + (size_t)t * VAL_DIM, *out1 = PGF(P->out1);
    const __global float *nw = CF32(L->ssm_norm), *sign6144 = CF32(Mp->sign6144);
    for (int h = sg; h < N_HV; h += NSG) {
        float s = 0.0f;
        for (int i = lane; i < 128; i += 16) s += o_gdn[h * 128 + i] * o_gdn[h * 128 + i];
        s = sub_group_reduce_add(s);
        if (lane == 0) rinv[h] = rsqrt(s / 128 + EPS);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int n = lid; n < VAL_DIM; n += WG) {
        const int gh = n >> 7, d = n & 127;
        const int j = (gh % 3) * N_HK + gh / 3;
        const float z = out1[(size_t)t * 16384 + QKV_DIM + j * 128 + d];
        stg[PADX(n)] = o_gdn[j * 128 + d] * rinv[j] * nw[d] * mk_silu(z) * sign6144[n];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    fwht_blocks(act, stg, VAL_DIM / 1024, 1.0f);
    pm_quant_row(act, VAL_DIM, t, M, (__global char *)P->Aq, (__global ushort *)P->SA);
}

// q/k norm + rope; K/V rows into the cache (needs 32 sub-groups)
PM_ROW_ATTR void pm_attn_qkv(const __global layer_t *L, const __global pm_t *P, int t, int M) {
    const int sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int ld = N_Q * 512 + 2 * N_KV * HEAD_D;
    const __global float *row = PGF(P->out1) + (size_t)t * ld;
    const __global float *src = sg < 24 ? row + sg * 512 : sg < 28 ? row + 12288 + (sg - 24) * 256
                                                                    : row + 12288 + 1024 + (sg - 28) * 256;
    float vr[16];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        vr[i] = src[i * 16 + lane];
        ss += vr[i] * vr[i];
    }
    if (sg < 28) {
        const float rn = rsqrt(sub_group_reduce_add(ss) / HEAD_D + EPS);
        const __global float *nw = CF32(sg < 24 ? L->q_norm : L->k_norm);
#pragma unroll
        for (int i = 0; i < 16; ++i) vr[i] *= rn * nw[i * 16 + lane];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int d = i * 16 + lane;
            const float th = (float)t * exp2(-(float)d * (2.0f / 64.0f) * log2(ROPE_BASE));
            float sn, cs;
            sn = sincos(th, &cs);
            const float x0 = vr[i], x1 = vr[i + 2];
            vr[i] = x0 * cs - x1 * sn;
            vr[i + 2] = x0 * sn + x1 * cs;
        }
    }
    if (sg < 24) {
        __global float *Q = PGF(P->Q);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            Q[((size_t)t * N_Q + sg) * HEAD_D + i * 16 + lane] = vr[i] * 0.0625f;
            ((__global half *)(Q + (size_t)M * N_Q * HEAD_D))[((size_t)t * N_Q + sg) * HEAD_D + i * 16 + lane] =
                convert_half(vr[i] * 0.0625f);
        }
    } else {
        const int g = (sg - 24) & 3;
        __global half *dst = (__global half *)(sg < 28 ? L->kcache : L->vcache) + ((size_t)t * N_KV + g) * HEAD_D;
#pragma unroll
        for (int i = 0; i < 16; ++i) dst[i * 16 + lane] = convert_half(vr[i]);
    }
}

PM_ROW_ATTR void pm_attn(const __global model_t *Mp, const __global layer_t *L, const __global pm_t *P, int M, int t,
                    __local float *pool) {
    const int lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    __local float *stg = pool, *sc = pool + 6528, *lsum = pool + 27232;
    __local half *act = (__local half *)(pool + 18816);
    const __global half *kcache = (const __global half *)L->kcache, *vcache = (const __global half *)L->vcache;
    const __global float *out1 = PGF(P->out1), *sign6144 = CF32(Mp->sign6144);
    const int nk = t + 1, ld = N_Q * 512 + 2 * N_KV * HEAD_D;
    const __global float *q = PGF(P->Q) + (size_t)t * N_Q * HEAD_D;
    for (int u = sg; u < nk * N_KV; u += NSG) {
        const int tt = u / N_KV, g = u % N_KV;
        float kr[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) kr[i] = vload_half(((size_t)tt * N_KV + g) * HEAD_D + i * 16 + lane, kcache);
        for (int hh = 0; hh < 6; ++hh) {
            const int hq = g * 6 + hh;
            float s = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) s += kr[i] * q[hq * HEAD_D + i * 16 + lane];
            s = sub_group_reduce_add(s);
            if (lane == 0) sc[hq * PF_MAXQ + tt] = s;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < N_Q) {
        float m = -INFINITY;
        for (int tt = lane; tt < nk; tt += 16) m = fmax(m, sc[sg * PF_MAXQ + tt]);
        m = sub_group_reduce_max(m);
        float s = 0.0f;
        for (int tt = lane; tt < nk; tt += 16) {
            const float e = exp(sc[sg * PF_MAXQ + tt] - m);
            sc[sg * PF_MAXQ + tt] = e;
            s += e;
        }
        s = sub_group_reduce_add(s);
        if (lane == 0) lsum[sg] = s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    {
        const int d = lid & 255;
        for (int hq = lid >> 8; hq < N_Q; hq += WG / 256) {
            const int g = hq / 6;
            float acc = 0.0f;
            for (int tt = 0; tt < nk; ++tt)
                acc += sc[hq * PF_MAXQ + tt] * vload_half(((size_t)tt * N_KV + g) * HEAD_D + d, vcache);
            const int e = hq * HEAD_D + d;
            stg[PADX(e)] = acc / lsum[hq] * mk_sigmoid(out1[(size_t)t * ld + hq * 512 + 256 + d]) * sign6144[e];
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    fwht_blocks(act, stg, VAL_DIM / 1024, 1.0f);
    pm_quant_row(act, VAL_DIM, t, M, (__global char *)P->Aq, (__global ushort *)P->SA);
}

PM_ROW_ATTR void pm_swiglu_row(const __global pm_t *P, int M, int t, __local float *pool) {
    __local float *stg = pool;
    __local half *act = (__local half *)(pool + 18496);
    const __global float *g = PGF(P->gu) + (size_t)t * 2 * FF_DIM;
    for (int e = get_local_id(0); e < FF_DIM; e += WG) stg[PADX(e)] = mk_silu(g[e]) * g[FF_DIM + e];
    barrier(CLK_LOCAL_MEM_FENCE);
    fwht_blocks(act, stg, FF_DIM / 1024, 1.0f);
    pm_quant_row(act, FF_DIM, t, M, (__global char *)P->Aq, (__global ushort *)P->SA);
}

#if !defined(PM_OLDROWS) && !defined(PM_KSPLIT)
#define PM_BLKROWS
#include "pm_rows.clh"
#endif

// GEMM i of the layer (0 GDN w1, 1 wo, 2 gate_up, 3 down, 4 attention w1) with its gcfg / wgcfg fields
inline void pm_gemm_i(int i, int gcfg, int wgcfg, const __global char *Aq, const __global ushort *SA, u64_t B,
                      u64_t SB, __global float *C, int accumulate, int M, int N, int K,
                      volatile __global atomic_uint *q, __local int *qs, const __global pm_t *P) {
    const int f = gcfg >> (6 * i), cfg = f & 7, map = f >> 3 & 3, w = wgcfg >> (5 * i);
#ifdef PM_DYN
    if (map == 3)
        pm_gemm_wg_dyn(Aq, SA, B, SB, C, accumulate, M, N, K, cfg, 1 << (w & 7), 1 << (w >> 3 & 3), q, qs,
                       (const __global uint *)P->sfc + i * PM_SFC_STRIDE);
#else
    if (map == 3) pm_gemm_wg(Aq, SA, B, SB, C, accumulate, M, N, K, cfg, 1 << (w & 7), 1 << (w >> 3 & 3));
#endif
    else pm_gemm(Aq, SA, B, SB, C, accumulate, M, N, K, cfg, map, f >> 5 & 1);
}

// ---------------------------------------------------------------- the prompt kernel
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
#define PM_SYNC { gsync(ctr, &tgt); if (tsk == stop) return; }
// gcfg: 6-bit fields (GDN w1, wo, gate_up, down, attention w1), each pm_gemm cfg | map << 3 | stream-K << 5
// wgcfg: 5-bit fields per GEMM (as gcfg), log2 wg_m | log2 wg_n << 3 of the TernOCL grid used when map == 3
// ksplit: split-K slices of wo (bits 0-3) and down (bits 4-7), 1 = off, 15 = stream-K with fix-up (8 x 64 tiles)
__kernel void prefill_mk(const __global model_t *Mp, const __global pm_t *P, int M, int nlayers, int stop, int gcfg,
                         int ksplit, int wgcfg) {
    __local float pool[PM_POOL];
    __local int qs[2];
    const int G = get_num_groups(0), wg = get_group_id(0);
    volatile __global atomic_uint *ctr = (volatile __global atomic_uint *)P->ctr;
    uint tgt = 0;
#ifdef TS
    __global ulong *tsb = (__global ulong *)P->ts;
    if (get_local_id(0) == 0) tsb[1000 * 64 + wg] = intel_get_cycle_counter();
#else
    __global ulong *tsb = 0;
#endif
    int tsk = 0;
    __global float *X = PGF(P->X), *part = PGF(P->part);
#ifdef PM_KSPLIT
    const bool sko = (ksplit & 15) == 15, skd = ((ksplit >> 4) & 15) == 15;
    const int so = sko ? 1 : max(ksplit & 15, 1), sd = skd ? 1 : max((ksplit >> 4) & 15, 1);
    __global float *skpart = part + (size_t)PF_MAXR * 16 * E_DIM - 1024 * 512 - 1024;
    volatile __global atomic_uint *skflag = (volatile __global atomic_uint *)(skpart + 1024 * 512);
    for (int i = get_global_id(0); i < 1024; i += get_global_size(0)) atomic_store_explicit(skflag + i, 0u, memory_order_relaxed, memory_scope_device);
#else
    const int so = 1, sd = 1;
#endif
#define GC_(i) ((gcfg >> (6 * (i))) & 7), ((gcfg >> (6 * (i) + 3)) & 3), ((gcfg >> (6 * (i) + 5)) & 1)
#define PM_Q ctr + 64 + tsk, qs, P
    __global char *Aq = (__global char *)P->Aq;
    __global ushort *SA = (__global ushort *)P->SA;
#ifndef PM_NOROWS
    for (int t = wg; t < M; t += G) pm_embed(Mp, (const __global uint *)P->toks, X, t, pool);
#endif
    if (nlayers > 0) {
        const int f = Mp->L[0].is_attn ? 24 : 0;
        if ((gcfg >> (f + 5)) & 1)
            pm_zero_tail(PGF(P->out1), M, Mp->L[0].is_attn ? N_Q * 512 + 2 * N_KV * HEAD_D : 16384, (gcfg >> f) & 7);
    }
    PM_SYNC;
    for (int l = 0; l < nlayers; ++l) {
        const __global layer_t *L = &Mp->L[l];
        const __global pm_layer_t *PL = &P->L[l];
        const bool att = L->is_attn != 0;
        const int n1 = att ? N_Q * 512 + 2 * N_KV * HEAD_D : 16384;
#ifndef PM_NOROWS
#ifdef PM_BLKROWS_ALL
        PM_TASKS(M * 5) pm_norm_blk(X, CF32(L->attn_norm_s), att ? 0 : (__global half *)P->XS, task / 5, task % 5, M, Aq, SA);
#else
        for (int t = wg; t < M; t += G) {
            pm_fold_row(X, part, l ? sd - 1 : 0, t, M);
            pm_norm_row(X, CF32(L->attn_norm_s), att ? 0 : (__global half *)P->XS, t, M, Aq, SA, pool);
        }
#endif
#endif
        PM_SYNC;
#ifndef PM_NOROWS
        if (!att)
            for (int task = wg; task < 6 * ((M + 7) / 8); task += G)
                pm_ab((const __global half *)P->XS, (const __global half *)PL->wab, M, PGF(P->ab), task, pool);
#endif
        const int f1 = att ? 24 : 0;
        pm_gemm_i(att ? 4 : 0, gcfg, wgcfg, Aq, SA, PL->b1, PL->s1, PGF(P->out1), 0, M, n1, E_DIM, PM_Q);
        PM_SYNC;
#ifndef PM_NOROWS
        if (!att) {
#ifdef PM_BLKROWS
            PM_TASKS(M * 80) pm_gdn_prep_blk(L, P, task / 80, task % 80, M);
#else
            for (int t = wg; t < M; t += G) pm_gdn_prep(L, P, M, t, pool);
#endif
            PM_SYNC;
#if defined(PM_BLKROWS) && !defined(PM_SCAN_OLD)
#ifdef PM_SCAN_8X2
            PM_TASKS(N_HV * 16) pm_gdn_scan8x2(L, P, M, task);
#else
            PM_TASKS(N_HV * 16) pm_gdn_scan_t8(L, P, M, task);
#endif
#else
            for (int task = pm_slot(1); task < N_HV * (128 / PM_GC); task += pm_nsg_total()) pm_gdn_scan(L, P, M, task);
#endif
            PM_SYNC;
#ifdef PM_BLKROWS_ALL
            PM_TASKS(M * 6) pm_gdn_out_blk(Mp, L, P, task / 6, task % 6, M);
#else
            for (int t = wg; t < M; t += G) pm_gdn_out(Mp, L, P, M, t, pool);
#endif
        } else {
#if NSG > 32
            if (get_sub_group_id() < 32)
#endif
                for (int t = wg; t < M; t += G) pm_attn_qkv(L, P, t, M);
            PM_SYNC;
#if defined(PM_BLKROWS) && defined(PM_FATTN)
#ifdef PM_FATTN_SG
            PM_TASKS(FATTN_TASKS(M))
            fattn_task(PGF(P->Q), (const __global half *)L->kcache, (const __global half *)L->vcache, PGF(P->O), M, task);
#else
            {  // two teams per work-group: heads 2 hp, 2 hp + 1 of one query tile (same key count: lockstep barriers)
                const int nqt = (M + FATTN_QT - 1) / FATTN_QT, team = get_sub_group_id() / FATTN_NT;
                for (int task = wg; task < nqt * (N_Q / 2); task += G)
                    fattn_team(PGF(P->Q), (const __global half *)L->kcache, (const __global half *)L->vcache, PGF(P->O), M,
                               (nqt - 1 - task / (N_Q / 2)) * FATTN_QT, (task % (N_Q / 2)) * 2 + team,
                               get_sub_group_id() % FATTN_NT, pool + team * FATTN_TEAM_SLM);
            }
#endif
            PM_SYNC;
            PM_TASKS(M * 6) pm_attn_out_blk(Mp, P, task / 6, task % 6, M);
#elif defined(PM_BLKROWS)
#if defined(PM_ATTN_SLM) && defined(PM_ATTN_HEAD)
            PM_TASKS(M * N_Q) pm_attn_head_slm(L, P, task / N_Q, task % N_Q, pool + get_sub_group_id() * 512);
            PM_SYNC;
            PM_TASKS(M * 6) pm_attn_out_blk(Mp, P, task / 6, task % 6, M);
#elif defined(PM_ATTN_SLM)
            PM_TASKS(M * 6) pm_attn_blk_slm(Mp, L, P, task / 6, task % 6, M, pool + get_sub_group_id() * 512);
#else
            PM_TASKS(M * 6) pm_attn_blk(Mp, L, P, task / 6, task % 6, M);
#endif
#else
#if PF_MAXQ > 512
#error "the work-group-per-row prefill_mk attention (PM_OLDROWS / PM_KSPLIT) keeps 24 x PF_MAXQ scores in SLM"
#endif
            for (int t = wg; t < M; t += G) pm_attn(Mp, L, P, M, t, pool);
#endif
        }
#else
        if (!att) {
            PM_SYNC;
            PM_SYNC;
        } else {
            PM_SYNC;
        }
#endif
        PM_SYNC;
#ifdef PM_KSPLIT
        if (sko) pm_gemm_sk(Aq, SA, PL->bo, PL->so, X, skpart, skflag, tsk + 1, M, E_DIM, VAL_DIM, gcfg >> 9 & 3);
        else if (so > 1) pm_gemm_split(Aq, SA, PL->bo, PL->so, X, part, M, E_DIM, VAL_DIM, gcfg >> 6 & 7, gcfg >> 9 & 3, so);
        else pm_gemm_i(1, gcfg, wgcfg, Aq, SA, PL->bo, PL->so, X, 1, M, E_DIM, VAL_DIM, PM_Q);
#else
        pm_gemm_i(1, gcfg, wgcfg, Aq, SA, PL->bo, PL->so, X, 1, M, E_DIM, VAL_DIM, PM_Q);
#endif
        PM_SYNC;
        if ((gcfg >> 17) & 1) pm_zero_tail(PGF(P->gu), M, 2 * FF_DIM, (gcfg >> 12) & 7);
        if (l + 1 < nlayers) {
            const bool na = Mp->L[l + 1].is_attn != 0;
            const int f = na ? 24 : 0;
            if ((gcfg >> (f + 5)) & 1) pm_zero_tail(PGF(P->out1), M, na ? N_Q * 512 + 2 * N_KV * HEAD_D : 16384, (gcfg >> f) & 7);
        }
#ifndef PM_NOROWS
#ifdef PM_BLKROWS_ALL
        PM_TASKS(M * 5) pm_norm_blk(X, CF32(L->post_norm_s), 0, task / 5, task % 5, M, Aq, SA);
#else
        for (int t = wg; t < M; t += G) {
            pm_fold_row(X, part, so - 1, t, M);
            pm_norm_row(X, CF32(L->post_norm_s), 0, t, M, Aq, SA, pool);
        }
#endif
#endif
        PM_SYNC;
        pm_gemm_i(2, gcfg, wgcfg, Aq, SA, PL->bgu, PL->sgu, PGF(P->gu), 0, M, 2 * FF_DIM, E_DIM, PM_Q);
        PM_SYNC;
#ifndef PM_NOROWS
#ifdef PM_BLKROWS
        PM_TASKS(M * 17) pm_swiglu_blk(P, task / 17, task % 17, M);
#else
        for (int t = wg; t < M; t += G) pm_swiglu_row(P, M, t, pool);
#endif
#endif
        PM_SYNC;
#ifdef PM_KSPLIT
        if (skd) pm_gemm_sk(Aq, SA, PL->bd, PL->sd, X, skpart, skflag, tsk + 1, M, E_DIM, FF_DIM, gcfg >> 21 & 3);
        else if (sd > 1) pm_gemm_split(Aq, SA, PL->bd, PL->sd, X, part, M, E_DIM, FF_DIM, gcfg >> 18 & 7, gcfg >> 21 & 3, sd);
        else pm_gemm_i(3, gcfg, wgcfg, Aq, SA, PL->bd, PL->sd, X, 1, M, E_DIM, FF_DIM, PM_Q);
#else
        pm_gemm_i(3, gcfg, wgcfg, Aq, SA, PL->bd, PL->sd, X, 1, M, E_DIM, FF_DIM, PM_Q);
#endif
        PM_SYNC;
    }
    if (nlayers > 0)
        for (int t = wg; t < M; t += G) pm_fold_row(X, part, sd - 1, t, M);
}

