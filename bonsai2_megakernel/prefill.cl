// Batched prefill for the Bonsai megakernel engine: prompt tokens 0..M-1 (pos0 = 0) in one pass
// per op, writing the KV cache, GDN states and conv states that the decode megakernel continues from.
#ifdef PF_GEMM_ONLY
#include "bonsai_head.cl"
#else
#include "bonsai.cl"
#endif

#ifndef GMB
#define GMB 8  // 8-row DPAS blocks per sub-group (64 rows)
#endif
#define PF_MAXQ 2048

// physical tile of logical tile j in the decode layout (equal contiguous ranges per sub-group t)
inline size_t tile_phys(long j, long total, int T) {
    const long t = ((j + 1) * T + total - 1) / total - 1;
    const long j0 = total * t / T;
    return (size_t)(j - j0) * T + t;
}

#ifndef GNB
#define GNB 1  // column blocks per sub-group (A reads reused GNB times)
#endif
// out[m][n] (+)= sum_k A[m][k] W[n][k]; sub-group = (GNB column blocks, 64-row chunk, k-split)
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_gemm(const __global half *A, int Mrows, const __global uint *B, const __global ushort *S, int N,
                      int K, int T, int KS, __global float *out, __global float *part, int accumulate) {
    const int lane = get_sub_group_local_id();
    const int sgid = get_global_id(0) / 16;
    const int nbk = N / 16 / GNB, nrc = (Mrows + 8 * GMB - 1) / (8 * GMB);
    const int cbg = sgid % nbk, rc = (sgid / nbk) % nrc, ks = sgid / (nbk * nrc);
    const int nsteps = K / GS, per = nsteps / KS, s0 = ks * per;
    const long total = (long)(N / 16) * nsteps;
    const int m0 = rc * 8 * GMB;
    float8 acc[GNB][GMB];
#pragma unroll
    for (int j = 0; j < GNB; ++j)
#pragma unroll
        for (int i = 0; i < GMB; ++i) acc[j][i] = 0.0f;
    // owner sub-group range [j0, j1) of each column block's current tile, advanced incrementally
    uint ot[GNB], oj0[GNB], oj1[GNB];
    const uint tot = (uint)total;
#pragma unroll
    for (int j = 0; j < GNB; ++j) {
        const uint jj = (uint)((cbg * GNB + j) * nsteps + s0);
        ot[j] = (uint)(((ulong)(jj + 1) * T + tot - 1) / tot) - 1;
        oj0[j] = (uint)((ulong)tot * ot[j] / T);
        oj1[j] = (uint)((ulong)tot * (ot[j] + 1) / T);
    }
#define TPHYS(j, jj) (((jj) >= oj1[j] ? (ot[j]++, oj0[j] = oj1[j], oj1[j] = (uint)((ulong)tot * (ot[j] + 1) / T)) : 0), \
                      (size_t)((jj) - oj0[j]) * T + ot[j])
    uint8 wn[GNB];
    ushort sn[GNB];
#pragma unroll
    for (int j = 0; j < GNB; ++j) {
        const size_t p = TPHYS(j, (uint)((cbg * GNB + j) * nsteps + s0));
        wn[j] = intel_sub_group_block_read8(B + p * 128);
        sn[j] = intel_sub_group_block_read_us(S + p * 16);
    }
    for (int s = s0; s < s0 + per; ++s) {
        uint w[GNB][8], s2[GNB];
#pragma unroll
        for (int j = 0; j < GNB; ++j) {
            w[j][0] = wn[j].s0; w[j][1] = wn[j].s1; w[j][2] = wn[j].s2; w[j][3] = wn[j].s3;
            w[j][4] = wn[j].s4; w[j][5] = wn[j].s5; w[j][6] = wn[j].s6; w[j][7] = wn[j].s7;
            s2[j] = (uint)sn[j] * 0x10001u;
            if (s + 1 < s0 + per) {  // next tile in flight during this tile's DPAS
                const size_t p = TPHYS(j, (uint)((cbg * GNB + j) * nsteps + s + 1));
                wn[j] = intel_sub_group_block_read8(B + p * 128);
                sn[j] = intel_sub_group_block_read_us(S + p * 16);
            }
        }
#pragma unroll
        for (int c2 = 0; c2 < 4; ++c2) {
            // one 32-row x 32-k A read per 32-row block feeds 2 k16 steps x 4 row blocks x GNB column blocks
            ushort a[GMB / 4][64];
#pragma unroll
            for (int ib = 0; ib < GMB / 4; ++ib)
                if (m0 + 32 * ib < Mrows)
                    intel_sub_group_2d_block_read_16b_32r16x2c((__global void *)A, K * 2, Mrows, K * 2,
                                                              (int2)(s * GS + 32 * c2, m0 + 32 * ib), a[ib]);
#pragma unroll
            for (int hh = 0; hh < 2; ++hh)
#pragma unroll
                for (int j = 0; j < GNB; ++j) {
                    const int8 b = dq_word(w[j][2 * c2 + hh], s2[j]);
#pragma unroll
                    for (int i = 0; i < GMB; ++i)
                        if (m0 + 8 * i < Mrows)
                            acc[j][i] = MAD(as_short8(vload8(0, &a[i / 4][hh * 32 + 8 * (i % 4)])), b, acc[j][i]);
                }
        }
    }
#pragma unroll
    for (int j = 0; j < GNB; ++j)
#pragma unroll
        for (int i = 0; i < GMB; ++i)
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int m = m0 + 8 * i + r;
                if (m < Mrows) {
                    const size_t idx = (size_t)m * N + (cbg * GNB + j) * 16 + lane;
                    if (KS == 1) out[idx] = accumulate ? out[idx] + acc[j][i][r] : acc[j][i][r];
                    else part[(size_t)ks * Mrows * N + idx] = acc[j][i][r];
                }
            }
}

#ifndef PF_GEMM_ONLY
__kernel void pf_reduce(const __global float *part, int KS, int n, __global float *out, int accumulate) {
    const int i = get_global_id(0);
    if (i >= n) return;
    float v = 0.0f;
    for (int k = 0; k < KS; ++k) v += part[(size_t)k * n + i];
    out[i] = accumulate ? out[i] + v : v;
}

inline void act_to_global(const __local half *act, __global half *dst, int n) {
    for (int i = get_local_id(0); i < n; i += WG) dst[i] = act[i];
}

// embedding rows (inverse Hadamard), one work-group per token
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_embed(const __global model_t *Mp, const __global uint *toks, __global float *X) {
    __local float stg[E_DIM + E_DIM / 16];
    const int t = get_group_id(0), lid = get_local_id(0), lane = get_sub_group_local_id();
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
}

// A = H(rmsnorm(x) * w_signed) per row; XS (GDN layers) keeps rmsnorm(x) * w_signed before the Hadamard
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_norm(const __global float *X, const __global float *ws, __global half *A, __global half *XS) {
    __local half act[E_DIM];
    __local float stg[E_DIM + E_DIM / 16];
    __local float psum[NSG];
    const int t = get_group_id(0);
    const float rinv = stage_norm(stg, psum, X + (size_t)t * E_DIM, ws);
    if (XS) {
        for (int k = get_local_id(0); k < E_DIM; k += WG) XS[(size_t)t * E_DIM + k] = convert_half(stg[PADX(k)] * rinv);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    fwht_blocks(act, stg, E_DIM / 1024, rinv);
    act_to_global(act, A + (size_t)t * E_DIM, E_DIM);
}

// alpha|beta for all tokens: ab[M][96] = XS[M][5120] * Wab[96][5120]^T (fp16 DPAS); work-group =
// (16-column block, 8-row block), its 16 sub-groups split K and reduce through SLM
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_ab(const __global half *XS, const __global half *Wab, int Mrows, __global float *ab) {
    __local float red[16][8][16];
    const int lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int cb = get_group_id(0) % 6, rb = get_group_id(0) / 6;
    const __global uint *wr = (const __global uint *)(Wab + (size_t)(cb * 16 + lane) * E_DIM);
    float8 acc = 0.0f;
#pragma unroll 4
    for (int k0 = sg * (E_DIM / 16); k0 < (sg + 1) * (E_DIM / 16); k0 += 16) {
        ushort a[8];
        intel_sub_group_2d_block_read_16b_8r16x1c((__global void *)XS, E_DIM * 2, Mrows, E_DIM * 2,
                                                 (int2)(k0, rb * 8), a);
        const int8 bv = as_int8(vload8(0, wr + k0 / 2));
        acc = intel_sub_group_f16_f16_matrix_mad_k16(as_short8(vload8(0, a)), bv, acc);
    }
#pragma unroll
    for (int r = 0; r < 8; ++r) red[sg][r][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < 8) {
        float v = 0.0f;
        for (int j = 0; j < 16; ++j) v += red[j][sg][lane];
        const int m = rb * 8 + sg;
        if (m < Mrows) ab[m * 96 + cb * 16 + lane] = v;
    }
}

// gated delta rule over the prompt, one 256-thread work-group per (v-head, v-half); state in registers
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_gdn(int Mrows, const __global float *out1, const __global float *ab, const __global float *convw,
                     __global float *conv_state, int pout, const __global float *dt_bias, const __global float *ssm_a,
                     __global float *state, __global float *o) {
    __local float sq[128], sk[128], sv[64], red[4 * 64], dl[64], misc[4];
    const int task = get_group_id(0), h = task >> 1, vh = task & 1, kh = h % N_HK;
    const int lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int vb = sg & 3, kb = sg >> 2;
    __global float *Sp = state + ((size_t)h * 128 + kb * 32) * 128 + vh * 64 + vb * 16 + lane;
    float st[32];
#pragma unroll
    for (int r = 0; r < 32; ++r) st[r] = Sp[r * 128];
    // conv channels owned by this thread: j = lid (q|k) and lid + 256 (v, lid < 64)
    int c[2];
    float4 w4[2];
    float s0[2] = {0.0f, 0.0f}, s1[2] = {0.0f, 0.0f}, s2[2] = {0.0f, 0.0f};
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int j = lid + q * 256;
        c[q] = j < 128 ? kh * 128 + j : j < 256 ? KEY_DIM + kh * 128 + (j - 128) : 2 * KEY_DIM + h * 128 + vh * 64 + (j - 256);
        w4[q] = j < 320 ? vload4(c[q], convw) : (float4)0.0f;
    }
    float curn[2], an = 0.0f, bn = 0.0f;
#pragma unroll
    for (int q = 0; q < 2; ++q) curn[q] = lid + q * 256 < 320 ? out1[c[q]] : 0.0f;
    if (sg == 2) an = ab[h], bn = ab[48 + h];
    for (int t = 0; t < Mrows; ++t) {
        float cur_t[2] = {curn[0], curn[1]};
        const float a_t = an, b_t = bn;
        if (t + 1 < Mrows) {
#pragma unroll
            for (int q = 0; q < 2; ++q)
                if (lid + q * 256 < 320) curn[q] = out1[(size_t)(t + 1) * 16384 + c[q]];
            if (sg == 2) an = ab[(t + 1) * 96 + h], bn = ab[(t + 1) * 96 + 48 + h];
        }
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const int j = lid + q * 256;
            if (j < 320) {
                const float cur = cur_t[q];
                const float y = mk_silu(w4[q].x * s0[q] + w4[q].y * s1[q] + w4[q].z * s2[q] + w4[q].w * cur);
                if (j < 128) sq[j] = y;
                else if (j < 256) sk[j - 128] = y;
                else sv[j - 256] = y;
                s0[q] = s1[q], s1[q] = s2[q], s2[q] = cur;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < 2) {
            __local float *vv = sg == 0 ? sq : sk;
            float s = 0.0f;
            for (int i = lane; i < 128; i += 16) s += vv[i] * vv[i];
            s = sub_group_reduce_add(s);
            if (lane == 0) misc[sg] = rsqrt(s + EPS) * (sg == 0 ? 0.08838834764831845f : 1.0f);
        } else if (sg == 2 && lane == 0) {
            const float a = a_t + dt_bias[h];
            const float sp = a > 20.0f ? a : log1p(exp(a));
            misc[2] = exp(sp * ssm_a[h]);
            misc[3] = mk_sigmoid(b_t);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const float qsc = misc[0], ksc = misc[1], decay = misc[2], beta = misc[3];
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            st[r] *= decay;
            kv += st[r] * sk[kb * 32 + r];
        }
        red[kb * 64 + vb * 16 + lane] = kv * ksc;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 64) dl[lid] = (sv[lid] - (red[lid] + red[64 + lid] + red[128 + lid] + red[192 + lid])) * beta;
        barrier(CLK_LOCAL_MEM_FENCE);
        const float d = dl[vb * 16 + lane] * ksc;
        float ov = 0.0f;
#pragma unroll
        for (int r = 0; r < 32; ++r) {
            st[r] += sk[kb * 32 + r] * d;
            ov += st[r] * sq[kb * 32 + r];
        }
        red[kb * 64 + vb * 16 + lane] = ov * qsc;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 64)
            o[(size_t)t * VAL_DIM + h * 128 + vh * 64 + lid] = red[lid] + red[64 + lid] + red[128 + lid] + red[192 + lid];
    }
#pragma unroll
    for (int r = 0; r < 32; ++r) Sp[r * 128] = st[r];
    // conv window after the prompt -> the ping-pong buffer the decode kernel reads at pos Mrows
    __global float *nst = conv_state + pout * 3 * QKV_DIM;
#pragma unroll
    for (int q = 0; q < 2; ++q) {
        const int j = lid + q * 256;
        if (j < 320 && (j >= 256 || (vh == 0 && h < N_HK))) {
            nst[c[q]] = s0[q];
            nst[QKV_DIM + c[q]] = s1[q];
            nst[2 * QKV_DIM + c[q]] = s2[q];
        }
    }
}

// GDN prefill, token-parallel part: conv1d + SiLU, L2-normed q (x 1/sqrt(128)) / k, decay and beta,
// and the conv window after the prompt; one work-group per token
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_gdn_prep(int Mrows, const __global float *out1, const __global float *convw,
                          __global float *conv_state, int pout, const __global float *ab, const __global float *dt_bias,
                          const __global float *ssm_a, __global float *QK, __global float *Vv, __global float *DB) {
    __local float qk[2 * KEY_DIM];
    const int t = get_group_id(0), lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    __global float *nst = conv_state + pout * 3 * QKV_DIM;
    for (int c = lid; c < QKV_DIM; c += WG) {
        float x[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) x[i] = t - 3 + i >= 0 ? out1[(size_t)(t - 3 + i) * 16384 + c] : 0.0f;
        const float4 w4 = vload4(c, convw);
        const float y = mk_silu(w4.x * x[0] + w4.y * x[1] + w4.z * x[2] + w4.w * x[3]);
        if (c < 2 * KEY_DIM) qk[c] = y;
        else Vv[(size_t)t * VAL_DIM + c - 2 * KEY_DIM] = y;
        if (t == Mrows - 1) nst[c] = x[1], nst[QKV_DIM + c] = x[2], nst[2 * QKV_DIM + c] = x[3];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg < 2 * N_HK) {
        float v[8], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = qk[sg * 128 + i * 16 + lane], ss += v[i] * v[i];
        const float sc = rsqrt(sub_group_reduce_add(ss) + EPS) * (sg < N_HK ? 0.08838834764831845f : 1.0f);
#pragma unroll
        for (int i = 0; i < 8; ++i) QK[((size_t)t * 2 * N_HK + sg) * 128 + i * 16 + lane] = v[i] * sc;
    } else if (sg == 2 * N_HK && lane < 3) {
        for (int h = lane * 16; h < lane * 16 + 16; ++h) {
            const float a = ab[t * 96 + h] + dt_bias[h];
            const float sp = a > 20.0f ? a : log1p(exp(a));
            DB[t * 96 + h] = exp(sp * ssm_a[h]);
            DB[t * 96 + 48 + h] = mk_sigmoid(ab[t * 96 + 48 + h]);
        }
    }
}

#define GC 4  // state columns per sub-group
// GDN prefill, sequential part: every state column is independent; a sub-group owns GC columns of
// one v-head (lane = k rows lane + 16 i), no barriers, sub-group reductions only
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_gdn_scan(int Mrows, const __global float *QK, const __global float *Vv, const __global float *DB,
                          __global float *state, __global float *o) {
    const int lane = get_sub_group_local_id(), sgid = get_global_id(0) / 16;
    const int h = sgid / (128 / GC), v0 = (sgid % (128 / GC)) * GC, kh = h % N_HK;
    __global float *Sp = state + (size_t)h * 128 * 128 + v0;
    float S[8][GC];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float4 r = vload4(0, Sp + (size_t)(lane + 16 * i) * 128);
        S[i][0] = r.x, S[i][1] = r.y, S[i][2] = r.z, S[i][3] = r.w;
    }
    for (int t = 0; t < Mrows; ++t) {
        const float dec = DB[t * 96 + h], beta = DB[t * 96 + 48 + h];
        const __global float *qr = QK + ((size_t)t * 2 * N_HK + kh) * 128, *kr = qr + N_HK * 128;
        float kk[8], qq[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) kk[i] = kr[lane + 16 * i], qq[i] = qr[lane + 16 * i];
        const float4 vv = vload4(0, Vv + (size_t)t * VAL_DIM + h * 128 + v0);
        const float vc[GC] = {vv.x, vv.y, vv.z, vv.w};
        float oc[GC];
#pragma unroll
        for (int c = 0; c < GC; ++c) {
            float kv = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) S[i][c] *= dec, kv += S[i][c] * kk[i];
            const float d = (vc[c] - sub_group_reduce_add(kv)) * beta;
            float ov = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) S[i][c] += kk[i] * d, ov += S[i][c] * qq[i];
            oc[c] = sub_group_reduce_add(ov);
        }
        if (lane == 0) vstore4((float4)(oc[0], oc[1], oc[2], oc[3]), 0, o + (size_t)t * VAL_DIM + h * 128 + v0);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) vstore4((float4)(S[i][0], S[i][1], S[i][2], S[i][3]), 0, Sp + (size_t)(lane + 16 * i) * 128);
}

// GDN output: per-head RMSNorm * ssm_norm * silu(z), grouped-order permutation, signs, Hadamard
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_gdn_out(const __global float *o_all, const __global float *out1, const __global float *nw,
                         const __global float *sign6144, __global half *A) {
    __local half act[VAL_DIM];
    __local float stg[VAL_DIM + VAL_DIM / 16];
    __local float rinv[N_HV];
    const int t = get_group_id(0), lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const __global float *o_gdn = o_all + (size_t)t * VAL_DIM;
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
    act_to_global(act, A + (size_t)t * VAL_DIM, VAL_DIM);
}

// attention q/k norm + rope; K/V rows into the cache, scaled q into Q [t][24][256]
__attribute__((reqd_work_group_size(512, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_attn_qkv(const __global float *out1, const __global float *q_norm, const __global float *k_norm,
                          __global half *kcache, __global half *vcache, __global float *Q) {
    const int t = get_group_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int ld = N_Q * 512 + 2 * N_KV * HEAD_D;
    const __global float *row = out1 + (size_t)t * ld;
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
        const __global float *nw = sg < 24 ? q_norm : k_norm;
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
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            Q[((size_t)t * N_Q + sg) * HEAD_D + i * 16 + lane] = vr[i] * 0.0625f;
            // fp16 copy after the M fp32 rows: the DPAS attention's A operand
            ((__global half *)(Q + (size_t)get_num_groups(0) * N_Q * HEAD_D))[((size_t)t * N_Q + sg) * HEAD_D + i * 16 + lane] =
                convert_half(vr[i] * 0.0625f);
        }
    } else {
        const int g = (sg - 24) & 3;
        __global half *dst = (sg < 28 ? kcache : vcache) + ((size_t)t * N_KV + g) * HEAD_D;
#pragma unroll
        for (int i = 0; i < 16; ++i) dst[i * 16 + lane] = convert_half(vr[i]);
    }
}

// causal attention for query t, sigmoid gate, signs, Hadamard -> A [t][6144]
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_attn(const __global float *Q, const __global half *kcache, const __global half *vcache,
                      const __global float *out1, const __global float *sign6144, __global half *A) {
    __local half act[VAL_DIM];
    __local float stg[VAL_DIM + VAL_DIM / 16];
    __local float sc[6 * PF_MAXQ];  // one kv group (6 q-heads) at a time: fits SLM up to PF_MAXQ keys
    __local float lsum[6];
    const int t = get_group_id(0), lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
    const int nk = t + 1, ld = N_Q * 512 + 2 * N_KV * HEAD_D;
    const __global float *q = Q + (size_t)t * N_Q * HEAD_D;
    for (int g = 0; g < N_KV; ++g) {
        for (int tt = sg; tt < nk; tt += NSG) {
            float kr[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) kr[i] = vload_half(((size_t)tt * N_KV + g) * HEAD_D + i * 16 + lane, kcache);
            for (int hh = 0; hh < 6; ++hh) {
                const int hq = g * 6 + hh;
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) s += kr[i] * q[hq * HEAD_D + i * 16 + lane];
                s = sub_group_reduce_add(s);
                if (lane == 0) sc[hh * PF_MAXQ + tt] = s;
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (sg < 6) {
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
            for (int hh = lid >> 8; hh < 6; hh += WG / 256) {
                const int hq = g * 6 + hh;
                float acc = 0.0f;
                for (int tt = 0; tt < nk; ++tt) acc += sc[hh * PF_MAXQ + tt] * vload_half(((size_t)tt * N_KV + g) * HEAD_D + d, vcache);
                const int e = hq * HEAD_D + d;
                stg[PADX(e)] = acc / lsum[hh] * mk_sigmoid(out1[(size_t)t * ld + hq * 512 + 256 + d]) * sign6144[e];
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    fwht_blocks(act, stg, VAL_DIM / 1024, 1.0f);
    act_to_global(act, A + (size_t)t * VAL_DIM, VAL_DIM);
}

// SwiGLU (down-input signs folded into the up rows) + Hadamard -> A [t][17408]
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_swiglu(const __global float *gu, __global half *A) {
    __local half act[FF_DIM];
    __local float stg[FF_DIM + FF_DIM / 16];
    const int t = get_group_id(0);
    const __global float *g = gu + (size_t)t * 2 * FF_DIM;
    for (int e = get_local_id(0); e < FF_DIM; e += WG) stg[PADX(e)] = mk_silu(g[e]) * g[FF_DIM + e];
    barrier(CLK_LOCAL_MEM_FENCE);
    fwht_blocks(act, stg, FF_DIM / 1024, 1.0f);
    act_to_global(act, A + (size_t)t * FF_DIM, FF_DIM);
}
// attention output after pf_fattn: sigmoid gate, signs, Hadamard -> A [t][6144]
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_attn_out(const __global float *O, const __global float *out1, const __global float *sign6144,
                          __global half *A) {
    __local half act[VAL_DIM];
    __local float stg[VAL_DIM + VAL_DIM / 16];
    const int t = get_group_id(0), ld = N_Q * 512 + 2 * N_KV * HEAD_D;
    for (int e = get_local_id(0); e < VAL_DIM; e += WG)
        stg[PADX(e)] = O[(size_t)t * VAL_DIM + e] * mk_sigmoid(out1[(size_t)t * ld + (e >> 8) * 512 + 256 + (e & 255)]) *
                       sign6144[e];
    barrier(CLK_LOCAL_MEM_FENCE);
    fwht_blocks(act, stg, VAL_DIM / 1024, 1.0f);
    act_to_global(act, A + (size_t)t * VAL_DIM, VAL_DIM);
}

#endif
