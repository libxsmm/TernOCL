// SLM staging layout: one pad float after every 16 (bank-conflict-free transposes)
#define PADX(e) ((e) + ((e) >> 4))
// FWHT of nblk 1024-blocks staged in SLM (fp32, transformed in place) -> act (fp16), scaled by scale/32.
// Shuffle-free: pass A holds e-bits {0-3, 8-9} in registers (lane = e-bits 4-7), pass B e-bits 4-7
// (lane = e-bits 0-3); the sub-group's own block goes through SLM in between.
inline void fwht_blocks(__local half *act, __local float *stg, int nblk, float scale) {
    const int lane = get_sub_group_local_id();
    const float sc = scale * (1.0f / 32.0f);
    for (int b = get_sub_group_id(); b < nblk; b += NSG) {
        __local float *blk = stg + b * 1088;  // padded: 1024 + 64
        float v[64];
#ifndef FWHT_SHUFFLE
#pragma unroll
        for (int hi = 0; hi < 4; ++hi) {
            const float16 t = vload16(0, blk + (hi << 8) + (hi << 4) + lane * 17);
            v[hi * 16 + 0] = t.s0; v[hi * 16 + 1] = t.s1; v[hi * 16 + 2] = t.s2; v[hi * 16 + 3] = t.s3;
            v[hi * 16 + 4] = t.s4; v[hi * 16 + 5] = t.s5; v[hi * 16 + 6] = t.s6; v[hi * 16 + 7] = t.s7;
            v[hi * 16 + 8] = t.s8; v[hi * 16 + 9] = t.s9; v[hi * 16 + 10] = t.sa; v[hi * 16 + 11] = t.sb;
            v[hi * 16 + 12] = t.sc; v[hi * 16 + 13] = t.sd; v[hi * 16 + 14] = t.se; v[hi * 16 + 15] = t.sf;
        }
#pragma unroll
        for (int bb = 1; bb < 64; bb <<= 1)
#pragma unroll
            for (int m = 0; m < 64; ++m)
                if (!(m & bb)) {
                    const float x0 = v[m], x1 = v[m | bb];
                    v[m] = x0 + x1;
                    v[m | bb] = x0 - x1;
                }
#pragma unroll
        for (int hi = 0; hi < 4; ++hi)
            vstore16((float16)(v[hi * 16 + 0], v[hi * 16 + 1], v[hi * 16 + 2], v[hi * 16 + 3], v[hi * 16 + 4],
                               v[hi * 16 + 5], v[hi * 16 + 6], v[hi * 16 + 7], v[hi * 16 + 8], v[hi * 16 + 9],
                               v[hi * 16 + 10], v[hi * 16 + 11], v[hi * 16 + 12], v[hi * 16 + 13], v[hi * 16 + 14],
                               v[hi * 16 + 15]),
                     0, blk + (hi << 8) + (hi << 4) + lane * 17);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (int m = 0; m < 64; ++m) v[m] = blk[m * 17 + lane];
#pragma unroll
        for (int bb = 1; bb < 16; bb <<= 1)
#pragma unroll
            for (int m = 0; m < 64; ++m)
                if (!(m & bb)) {
                    const float x0 = v[m], x1 = v[m | bb];
                    v[m] = x0 + x1;
                    v[m | bb] = x0 - x1;
                }
#else
#pragma unroll
        for (int m = 0; m < 64; ++m) v[m] = blk[m * 17 + lane];
        fwht1024(v);
#endif
#pragma unroll
        for (int m = 0; m < 64; ++m) act[b * 1024 + m * 16 + lane] = convert_half(v[m] * sc);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}

#ifndef FWHT_SG
// Work-group-distributed FWHT: pass 1/2 transform e-bits 0-7 of 256-element units (one sub-group each,
// transposed through SLM), pass 3 e-bits 8-9 of 4-element columns; all sub-groups busy.
inline void fwht_dist(__local half *act, __local float *stg, int nblk, float scale) {
    const int lane = get_sub_group_local_id();
    const float sc = scale * (1.0f / 32.0f);
    for (int u = get_sub_group_id(); u < nblk * 4; u += NSG) {
        __local float *ub = stg + u * 272;
        float v[16];
        const float16 t = vload16(0, ub + lane * 17);
        v[0] = t.s0; v[1] = t.s1; v[2] = t.s2; v[3] = t.s3; v[4] = t.s4; v[5] = t.s5; v[6] = t.s6; v[7] = t.s7;
        v[8] = t.s8; v[9] = t.s9; v[10] = t.sa; v[11] = t.sb; v[12] = t.sc; v[13] = t.sd; v[14] = t.se; v[15] = t.sf;
#pragma unroll
        for (int bb = 1; bb < 16; bb <<= 1)
#pragma unroll
            for (int m = 0; m < 16; ++m)
                if (!(m & bb)) {
                    const float x0 = v[m], x1 = v[m | bb];
                    v[m] = x0 + x1;
                    v[m | bb] = x0 - x1;
                }
        vstore16((float16)(v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12], v[13],
                           v[14], v[15]),
                 0, ub + lane * 17);
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
        for (int r = 0; r < 16; ++r) v[r] = ub[r * 17 + lane];
#pragma unroll
        for (int bb = 1; bb < 16; bb <<= 1)
#pragma unroll
            for (int m = 0; m < 16; ++m)
                if (!(m & bb)) {
                    const float x0 = v[m], x1 = v[m | bb];
                    v[m] = x0 + x1;
                    v[m | bb] = x0 - x1;
                }
#pragma unroll
        for (int r = 0; r < 16; ++r) ub[r * 17 + lane] = v[r];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int u = get_sub_group_id(); u < nblk * 4; u += NSG) {
        const int b = u >> 2, w0 = (u & 3) * 4;
        float v[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i)
#pragma unroll
            for (int j = 0; j < 4; ++j) v[i][j] = stg[b * 1088 + j * 272 + (w0 + i) * 17 + lane];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float a0 = v[i][0] + v[i][1], a1 = v[i][0] - v[i][1], a2 = v[i][2] + v[i][3], a3 = v[i][2] - v[i][3];
            const int e = b * 1024 + (w0 + i) * 16 + lane;
            act[e] = convert_half((a0 + a2) * sc);
            act[e + 256] = convert_half((a1 + a3) * sc);
            act[e + 512] = convert_half((a0 - a2) * sc);
            act[e + 768] = convert_half((a1 - a3) * sc);
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
}
#define fwht_blocks fwht_dist
#endif

// stg = x * w_signed (padded layout); returns 1/rms(x)
inline float stage_norm(__local float *stg, __local float *psum, const __global float *x, const __global float *ws) {
    float s = 0.0f;
    for (int i = get_local_id(0); i < E_DIM; i += WG) {
        const float v = x[i];
        s += v * v;
        stg[PADX(i)] = v * ws[i];
    }
    s = sub_group_reduce_add(s);
    if (get_sub_group_local_id() == 0) psum[get_sub_group_id()] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    float t = 0.0f;
    for (int i = 0; i < NSG; ++i) t += psum[i];
    return rsqrt(t / E_DIM + EPS);
}

// act = H(rmsnorm(x) * w_signed); returns 1/rms
inline float prologue_norm(__local half *act, __local float *stg, __local float *psum, const __global float *x,
                           const __global float *ws) {
    const float rinv = stage_norm(stg, psum, x, ws);
    fwht_blocks(act, stg, E_DIM / 1024, rinv);
    return rinv;
}

#ifdef TS
#define STAMP(w) if (get_local_id(0) == 0) tsb[(402 + (w) * 400 + tsk) * 64 + get_group_id(0)] = intel_get_cycle_counter()
#else
#define STAMP(w)
#endif
inline void zero_range(__global float *p, int n) {
    for (int i = get_global_id(0); i < n; i += get_global_size(0)) p[i] = 0.0f;
}

// max of x[r] over the 16 lanes for 8 rows in 8 xor-shuffles, all 8 row maxima in every lane
inline float8 dec_rowmax8(float8 x) {
    const int lane = get_sub_group_local_id();
    const bool b3 = lane & 8, b2 = lane & 4, b1 = lane & 2;
    float y[4], z[2];
#pragma unroll
    for (int c = 0; c < 4; ++c) y[c] = fmax(b3 ? x[c + 4] : x[c], sub_group_shuffle_xor(b3 ? x[c] : x[c + 4], 8));
#pragma unroll
    for (int c = 0; c < 2; ++c) z[c] = fmax(b2 ? y[c + 2] : y[c], sub_group_shuffle_xor(b2 ? y[c] : y[c + 2], 4));
    float w = fmax(b1 ? z[1] : z[0], sub_group_shuffle_xor(b1 ? z[0] : z[1], 2));
    w = fmax(w, sub_group_shuffle_xor(w, 1));
    float8 r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = sub_group_broadcast(w, 2 * i);  // row i = 4 bit3 + 2 bit2 + bit1 of the lane
    return r;
}

// ---------------------------------------------------------------- the token kernel
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void bonsai_token(const __global model_t *M, int pos, uint bar_base, uint tick_base, int nlayers, int flags) {
    __local half act[FF_DIM];
    __local float stg[FF_DIM + FF_DIM / 16];
    __local float scr[4240];
    __local float psum[NSG];
    __local layer_t Ls[2];
    const int lid = get_local_id(0), lane = get_sub_group_local_id(), sg = get_sub_group_id();
    const int G = get_num_groups(0), wg = get_group_id(0);
    __global uint *io = (__global uint *)M->io;
    volatile __global atomic_uint *ctr = (volatile __global atomic_uint *)(io + 16);
    uint tgt = bar_base;
    __global ulong *tsb = (__global ulong *)(io + 8192);
    int tsk = 0;
#ifdef TS
    if (lid == 0) tsb[400 * 64 + wg] = intel_get_cycle_counter();
#endif
    __global float *x = F32(M->x);
    __global float *out1 = F32(M->out1);
    __global float *ab = F32(M->ab);
    __global float *o_gdn = F32(M->o_gdn);
    __global float *gu = F32(M->gu);
    __global float *logits = F32(M->logits);
    __global float *part = F32(M->part);
    const __global float *sign5120 = CF32(M->sign5120);
    const __global float *sign6144 = CF32(M->sign6144);
    const __global float *sign17408 = CF32(M->sign17408);
    const int maxch = M->maxch;
    const int p = pos & 1;  // conv-state ping-pong parity

    uint pw[PRE][8], ps[PRE];
    fpre(nlayers > 0 ? M->L[0].w1 : M->head, pw, ps);

    // ---- P0: embedding (inverse Hadamard: H then signs), zero accumulators
    {
        // flags & 4: x already holds the hidden state (batched prefill), head only
        const uint tok = (flags & 1) ? io[1] : io[0];
        const __global uchar *row = (const __global uchar *)M->tok_embd + (size_t)tok * PQ2_ROW_BYTES;
        for (int e = lid; e < E_DIM && !(flags & 4); e += WG) {
            const __global uchar *blk = row + (e >> 7) * 34;
            const int off = e & 127;
            const int code = (blk[2 + (off >> 2)] >> (2 * (off & 3))) & 3;
            stg[PADX(e)] = (float)(code - 1) * vload_half(0, (const __global half *)blk);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        const int e0 = wg * (E_DIM / G), e1 = wg == G - 1 ? E_DIM : (wg + 1) * (E_DIM / G);
        for (int b = sg; b < E_DIM / 1024; b += NSG) {
            if (b * 1024 + 1024 <= e0 || b * 1024 >= e1) continue;
            float v[64];
#pragma unroll
            for (int m = 0; m < 64; ++m) v[m] = stg[PADX(b * 1024 + m * 16 + lane)];
            fwht1024(v);
#pragma unroll
            for (int m = 0; m < 64; ++m) {
                const int e = b * 1024 + m * 16 + lane;
                if (e >= e0 && e < e1 && !(flags & 4)) x[e] = v[m] * (1.0f / 32.0f) * sign5120[e];
            }
        }
        zero_range(out1, 16384);
        zero_range(gu, 2 * FF_DIM);
        if (!(flags & 2)) zero_range(logits, VOCAB);
        if (lid < sizeof(layer_t) / 4) ((__local uint *)&Ls[0])[lid] = ((const __global uint *)&M->L[0])[lid];
    }
    gsync(ctr, &tgt);

    for (int l = 0; l < nlayers; ++l) {
        const __local layer_t *L = &Ls[l & 1];
        const bool att = L->is_attn != 0;
        const bool adist = att && pos / ATT_CH + 1 >= ATT_DIST_MIN;  // distributed combine P2b
#ifdef DEC_LONG
        const bool flash = adist;  // long-context kernel: flash-decoding P2 on DPAS
#else
        const bool flash = false;
#endif
        // ---- P1: norm + in-projection
        {
            const float rinv = stage_norm(stg, psum, x, CF32(L->attn_norm_s));
            zero_range(gu, 2 * FF_DIM);
            if (!att) {
                // alpha / beta rows r = wg + i*G (bf16 [48][5120], 5120-signs folded on the host)
                __local float *red = scr;  // [3][NSG]
                float acc3[3] = {0.0f, 0.0f, 0.0f};
                const __global ushort *wr[3];
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const int r = min(wg + i * G, 2 * N_HV - 1);
                    wr[i] = (const __global ushort *)(r < N_HV ? L->alpha : L->beta) + (size_t)(r % N_HV) * E_DIM;
                }
                for (int k = lid; k < E_DIM; k += WG) {
                    const float xv = stg[PADX(k)];
#pragma unroll
                    for (int i = 0; i < 3; ++i) acc3[i] += as_float((uint)wr[i][k] << 16) * xv;
                }
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const float t = sub_group_reduce_add(acc3[i]);
                    if (lane == 0) red[i * NSG + sg] = t;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (lid < 3 && wg + lid * G < 2 * N_HV) {
                    float t = 0.0f;
                    for (int j = 0; j < NSG; ++j) t += red[lid * NSG + j];
                    ab[wg + lid * G] = t * rinv;
                }
            }
            fwht_blocks(act, stg, E_DIM / 1024, rinv);
            STAMP(0);
            frun(act, L->w1, out1, pw, ps);
            STAMP(1);
            fpre(L->wo, pw, ps);
        }
        gsync(ctr, &tgt);
        // ---- P2: gated delta rule / attention
#ifdef NO_P2
        if (0) {
#else
        if (!att) {
#endif
            __local float *sq = scr, *sk = scr + 128, *sv = scr + 256, *red = scr + 320, *dl = scr + 320 + NSG * 16,
                          *misc = scr + 320 + NSG * 16 + 64;
            const __global float *convw = CF32(L->conv_w);
            const __global float *cst = CF32(L->conv_state) + p * 3 * QKV_DIM;
            __global float *nst = F32(L->conv_state) + (1 - p) * 3 * QKV_DIM;
            for (int task = wg; task < 2 * N_HV; task += G) {
                const int h = task >> 1, vh = task & 1, kh = h % N_HK;
                if (lid < 320) {
                    int c;
                    __local float *dst;
                    if (lid < 128) c = kh * 128 + lid, dst = sq + lid;
                    else if (lid < 256) c = KEY_DIM + kh * 128 + (lid - 128), dst = sk + (lid - 128);
                    else c = 2 * KEY_DIM + h * 128 + vh * 64 + (lid - 256), dst = sv + (lid - 256);
                    const float cur = out1[c];
                    const float s0 = cst[c], s1 = cst[QKV_DIM + c], s2 = cst[2 * QKV_DIM + c];
                    const float4 w4 = vload4(c, convw);
                    *dst = mk_silu(w4.x * s0 + w4.y * s1 + w4.z * s2 + w4.w * cur);
                    if (lid >= 256 || (vh == 0 && h < N_HK)) {
                        nst[c] = s1;
                        nst[QKV_DIM + c] = s2;
                        nst[2 * QKV_DIM + c] = cur;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (sg < 2) {
                    __local float *vv = sg == 0 ? sq : sk;
                    float s = 0.0f;
                    for (int i = lane; i < 128; i += 16) s += vv[i] * vv[i];
                    s = sub_group_reduce_add(s);
                    // l2norm (eps under sqrt) ; q additionally scaled by 1/sqrt(128)
                    if (lane == 0) misc[sg] = rsqrt(s + EPS) * (sg == 0 ? 0.08838834764831845f : 1.0f);
                } else if (sg == 2 && lane == 0) {
                    const float a = ab[h] + CF32(L->dt_bias)[h];
                    const float sp = a > 20.0f ? a : log1p(exp(a));
                    misc[2] = exp(sp * CF32(L->ssm_a)[h]);
                    misc[3] = mk_sigmoid(ab[48 + h]);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                const float qsc = misc[0], ksc = misc[1], decay = misc[2], beta = misc[3];
#define GROWS (128 * 4 / NSG)
                const int vb = sg & 3, kb = sg >> 2;
                const int v = vh * 64 + vb * 16 + lane;
                __global float *Sp = F32(L->state) + ((size_t)h * 128 + kb * GROWS) * 128 + v;
                float st[GROWS];
                float kv = 0.0f;
#pragma unroll
                for (int i = 0; i < GROWS; ++i) {
                    st[i] = Sp[i * 128] * decay;
                    kv += st[i] * sk[kb * GROWS + i] * ksc;
                }
                red[kb * 64 + vb * 16 + lane] = kv;
                barrier(CLK_LOCAL_MEM_FENCE);
                if (lid < 64) {
                    float s = 0.0f;
                    for (int j = 0; j < NSG / 4; ++j) s += red[j * 64 + lid];
                    dl[lid] = (sv[lid] - s) * beta;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                const float d = dl[vb * 16 + lane];
                float o = 0.0f;
#pragma unroll
                for (int i = 0; i < GROWS; ++i) {
                    st[i] += sk[kb * GROWS + i] * ksc * d;
                    Sp[i * 128] = st[i];
                    o += st[i] * sq[kb * GROWS + i] * qsc;
                }
                red[kb * 64 + vb * 16 + lane] = o;
                barrier(CLK_LOCAL_MEM_FENCE);
                if (lid < 64) {
                    float s = 0.0f;
                    for (int j = 0; j < NSG / 4; ++j) s += red[j * 64 + lid];
                    o_gdn[h * 128 + vh * 64 + lid] = s;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        } else if (flash) {
            // flash-decoding on DPAS: every work-group computes q (24 heads, fp16 x 1/16) and the current k, v in SLM;
            // sub-group task = (kv group, 64-key chunk of [0, pos)): S = Q K^T (6 q-heads as DPAS rows, keys on lanes),
            // chunk softmax, O = P V, one partial (max, sum, 256 dims) per head; the current token is the last partial
            __local half *qh = act, *kvh = act + N_Q * HEAD_D;
            __global half *kcache = (__global half *)L->kcache;
            __global half *vcache = (__global half *)L->vcache;
            const int kvpitch = N_KV * HEAD_D * 2, nkc = (pos + 63) / 64;
            if (sg < 32) {  // 0..23 q heads, 24..27 k, 28..31 v of the current token
                const __global float *src = sg < 24 ? out1 + sg * 512
                                            : out1 + 12288 + (sg < 28 ? 0 : 1024) + ((sg - 24) & 3) * 256;
                float vr[16], ss = 0.0f;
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
                        const float th = (float)pos * exp2(-(float)d * (2.0f / 64.0f) * log2(ROPE_BASE));
                        float sn, cs;
                        sn = sincos(th, &cs);
                        const float x0 = vr[i], x1 = vr[i + 2];
                        vr[i] = x0 * cs - x1 * sn;
                        vr[i + 2] = x0 * sn + x1 * cs;
                    }
                }
                __local half *dst = sg < 24 ? qh + sg * HEAD_D : kvh + (sg - 24) * HEAD_D;
                const float sc = sg < 24 ? 0.0625f : 1.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) dst[i * 16 + lane] = convert_half(vr[i] * sc);
                if (wg == 0 && sg >= 24) {
                    __global half *cdst = (sg < 28 ? kcache : vcache) + ((size_t)pos * N_KV + ((sg - 24) & 3)) * HEAD_D;
#pragma unroll
                    for (int i = 0; i < 16; ++i) cdst[i * 16 + lane] = convert_half(vr[i]);
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            if (wg == 0 && sg < N_Q) {  // the current token's partial: (q.k, 1, v)
                const int g = sg / 6;
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) s += convert_float(qh[sg * HEAD_D + i * 16 + lane]) * convert_float(kvh[g * HEAD_D + i * 16 + lane]);
                s = sub_group_reduce_add(s);
                __global float *pp = part + ((size_t)sg * maxch + nkc) * (2 + HEAD_D);
#pragma unroll
                for (int i = 0; i < 16; ++i) pp[2 + i * 16 + lane] = convert_float(kvh[(4 + g) * HEAD_D + i * 16 + lane]);
                if (lane == 0) pp[0] = s, pp[1] = 1.0f;
            }
            for (int task = sg * G + wg; task < N_KV * nkc; task += G * NSG) {  // neighbours on different Xe cores
                const int g = task % N_KV, c = task / N_KV, k0 = c * 64;
                float8 s[4];
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) s[kb] = 0.0f;
                for (int kd = 0; kd < 16; ++kd) {
                    short8 qa;
#pragma unroll
                    for (int r = 0; r < 8; ++r) qa[r] = r < 6 ? as_short(qh[(g * 6 + r) * HEAD_D + kd * 16 + lane]) : (short)0;
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb) {
                        uint kt[8];  // K^T: lane = key k0 + 16 kb + lane, dims kd * 16 .. + 15
                        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void *)kcache, kvpitch, pos, kvpitch,
                                                                           (int2)(g * HEAD_D / 2 + kd * 8, k0 + kb * 16), kt);
                        s[kb] = intel_sub_group_f16_f16_matrix_mad_k16(qa, as_int8(vload8(0, kt)), s[kb]);
                    }
                }
                float8 mx = -INFINITY;
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    if (k0 + kb * 16 + lane >= pos) s[kb] = -INFINITY;
                    mx = fmax(mx, s[kb]);
                }
                mx = dec_rowmax8(mx);
                float8 lp = 0.0f;
                short8 pa[4];
#pragma unroll
                for (int kb = 0; kb < 4; ++kb) {
                    const float8 pv = exp(s[kb] - mx);
                    lp += pv;
                    pa[kb] = as_short8(convert_half8(pv));
                }
                for (int dq = 0; dq < 4; ++dq) {
                    float8 acc[4];
#pragma unroll
                    for (int j = 0; j < 4; ++j) acc[j] = 0.0f;
#pragma unroll
                    for (int kb = 0; kb < 4; ++kb)
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            uint vt[8];  // V: keys k0 + 16 kb .. + 15 x dims (4 dq + j) * 16 .. + 15, VNNI
                            intel_sub_group_2d_block_read_transform_16b_16r16x1c((__global void *)vcache, kvpitch, pos, kvpitch,
                                                                                (int2)(g * HEAD_D + (dq * 4 + j) * 16, k0 + kb * 16), vt);
                            acc[j] = intel_sub_group_f16_f16_matrix_mad_k16(pa[kb], as_int8(vload8(0, vt)), acc[j]);
                        }
#pragma unroll
                    for (int j = 0; j < 4; ++j)
#pragma unroll
                        for (int r = 0; r < 6; ++r)
                            part[((size_t)(g * 6 + r) * maxch + c) * (2 + HEAD_D) + 2 + (dq * 4 + j) * 16 + lane] = acc[j][r];
                }
#pragma unroll
                for (int r = 0; r < 6; ++r) {
                    const float lr = sub_group_reduce_add(lp[r]);
                    if (lane == 0) {
                        __global float *pp = part + ((size_t)(g * 6 + r) * maxch + c) * (2 + HEAD_D);
                        pp[0] = mx[r], pp[1] = lr;
                    }
                }
            }
        } else if (att) {
            // attention: task = (kv head g, chunk c of ATT_CH keys); K/V chunk staged in SLM (act region)
            __local float *qs = scr, *kc = scr + 6 * 256, *vc = kc + 256, *sc = vc + 256, *ml = sc + 6 * ATT_CH;
            __local half *kst = act, *vst = act + ATT_CH * HEAD_D;
            const int nch = pos / ATT_CH + 1;
            __global half *kcache = (__global half *)L->kcache;
            __global half *vcache = (__global half *)L->vcache;
            for (int task = wg; task < N_KV * nch; task += G) {
                const int g = task % N_KV, c = task / N_KV;
                const int t0 = c * ATT_CH, nt = min(ATT_CH, pos + 1 - t0);
                // stage cached K/V rows t0 .. t0+nt-1 (row pos is not in the cache yet: replaced below)
                for (int i = lid; i < nt * HEAD_D / 8; i += WG) {
                    const int tt = i / (HEAD_D / 8), d8 = i % (HEAD_D / 8);
                    if (t0 + tt == pos) continue;
                    const size_t o = ((size_t)(t0 + tt) * N_KV + g) * HEAD_D + d8 * 8;
                    vstore8(vload8(0, (const __global ushort *)kcache + o), 0, (__local ushort *)kst + tt * HEAD_D + d8 * 8);
                    vstore8(vload8(0, (const __global ushort *)vcache + o), 0, (__local ushort *)vst + tt * HEAD_D + d8 * 8);
                }
                if (sg < 8) {
                    // sg 0..5: q heads g*6+sg ; 6: k ; 7: v (current token)
                    const __global float *src = sg < 6 ? out1 + (g * 6 + sg) * 512
                                                : out1 + 12288 + (sg == 7 ? 1024 : 0) + g * 256;
                    float vr[16];
                    float ss = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        vr[i] = src[i * 16 + lane];
                        ss += vr[i] * vr[i];
                    }
                    if (sg < 7) {
                        const float rn = rsqrt(sub_group_reduce_add(ss) / HEAD_D + EPS);
                        const __global float *nw = CF32(sg < 6 ? L->q_norm : L->k_norm);
#pragma unroll
                        for (int i = 0; i < 16; ++i) vr[i] *= rn * nw[i * 16 + lane];
                        // neox rope on dims [0,64): pairs (d, d+32), d = i*16 + lane for i in {0,1}
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const int d = i * 16 + lane;
                            const float th = (float)pos * exp2(-(float)d * (2.0f / 64.0f) * log2(ROPE_BASE));
                            float sn, cs;
                            sn = sincos(th, &cs);
                            const float x0 = vr[i], x1 = vr[i + 2];
                            vr[i] = x0 * cs - x1 * sn;
                            vr[i + 2] = x0 * sn + x1 * cs;
                        }
                    }
                    if (sg < 6) {
#pragma unroll
                        for (int i = 0; i < 16; ++i) qs[sg * 256 + i * 16 + lane] = vr[i] * 0.0625f;
                    } else if (pos >= t0 && pos < t0 + nt) {
                        __local half *dst = (sg == 6 ? kst : vst) + (pos - t0) * HEAD_D;
#pragma unroll
                        for (int i = 0; i < 16; ++i) dst[i * 16 + lane] = convert_half(vr[i]);
                    }
                    if (c == 0 && sg >= 6) {
                        __global half *cdst = (sg == 6 ? kcache : vcache) + ((size_t)pos * N_KV + g) * HEAD_D;
#pragma unroll
                        for (int i = 0; i < 16; ++i) cdst[i * 16 + lane] = convert_half(vr[i]);
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                for (int tt = sg; tt < nt; tt += NSG) {
                    float kr[16];
#pragma unroll
                    for (int i = 0; i < 16; ++i) kr[i] = vload_half(tt * HEAD_D + i * 16 + lane, kst);
                    for (int hq = 0; hq < 6; ++hq) {
                        float s = 0.0f;
#pragma unroll
                        for (int i = 0; i < 16; ++i) s += kr[i] * qs[hq * 256 + i * 16 + lane];
                        s = sub_group_reduce_add(s);
                        if (lane == 0) sc[hq * ATT_CH + tt] = s;
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                if (sg < 6) {
                    float m = -INFINITY;
                    for (int tt = lane; tt < nt; tt += 16) m = fmax(m, sc[sg * ATT_CH + tt]);
                    m = sub_group_reduce_max(m);
                    float s = 0.0f;
                    for (int tt = lane; tt < nt; tt += 16) {
                        const float e = exp(sc[sg * ATT_CH + tt] - m);
                        sc[sg * ATT_CH + tt] = e;
                        s += e;
                    }
                    s = sub_group_reduce_add(s);
                    if (lane == 0) ml[sg * 2] = m, ml[sg * 2 + 1] = s;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                {
                    const int d = lid & 255;
                    for (int hq = lid >> 8; hq < 6; hq += WG / 256) {
                        float acc = 0.0f;
                        for (int tt = 0; tt < nt; ++tt) acc += sc[hq * ATT_CH + tt] * vload_half(tt * HEAD_D + d, vst);
                        __global float *pp = part + ((size_t)(g * 6 + hq) * maxch + c) * (2 + HEAD_D);
                        pp[2 + d] = acc;
                        if (d == 0) pp[0] = ml[hq * 2], pp[1] = ml[hq * 2 + 1];
                    }
                }
                barrier(CLK_LOCAL_MEM_FENCE);
            }
        }
        gsync(ctr, &tgt);
        // ---- P2b (long contexts): the chunk partials combined once, 16 dims of one head per sub-group, into o_gdn
        if (adist) {
            const int nch = flash ? (pos + 63) / 64 + 1 : pos / ATT_CH + 1;  // flash: 64-key partials + current token
            for (int u = sg * G + wg; u < N_Q * (HEAD_D / 16); u += G * NSG) {
                const int h = u / (HEAD_D / 16), d = (u % (HEAD_D / 16)) * 16 + lane;
                float m = -INFINITY;
                for (int c = lane; c < nch; c += 16) m = fmax(m, part[((size_t)h * maxch + c) * (2 + HEAD_D)]);
                m = sub_group_reduce_max(m);
                float s = 0.0f;
                for (int c = lane; c < nch; c += 16) {
                    const __global float *pp = part + ((size_t)h * maxch + c) * (2 + HEAD_D);
                    s += exp(pp[0] - m) * pp[1];
                }
                s = sub_group_reduce_add(s);
                float a[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const float rs = 1.0f / s;
                int c = 0;
                for (; c + 4 <= nch; c += 4)
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const __global float *pp = part + ((size_t)h * maxch + c + j) * (2 + HEAD_D);
                        a[j] += exp(pp[0] - m) * pp[2 + d];
                    }
                for (; c < nch; ++c) {
                    const __global float *pp = part + ((size_t)h * maxch + c) * (2 + HEAD_D);
                    a[0] += exp(pp[0] - m) * pp[2 + d];
                }
                o_gdn[h * HEAD_D + d] = ((a[0] + a[1]) + (a[2] + a[3])) * rs;
            }
            gsync(ctr, &tgt);
        }
        // ---- P3: gated norm / attention combine + output projection into the residual
        {
            if (!att) {
                __local float *rinv = scr;
                for (int h = sg; h < N_HV; h += NSG) {
                    float s = 0.0f;
                    for (int i = lane; i < 128; i += 16) s += o_gdn[h * 128 + i] * o_gdn[h * 128 + i];
                    s = sub_group_reduce_add(s);
                    if (lane == 0) rinv[h] = rsqrt(s / 128 + EPS);
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                const __global float *nw = CF32(L->ssm_norm);
                for (int n = lid; n < VAL_DIM; n += WG) {  // grouped order: head kh*3 + r
                    const int gh = n >> 7, d = n & 127;
                    const int j = (gh % 3) * N_HK + gh / 3;  // tiled head
                    const float z = out1[QKV_DIM + j * 128 + d];
                    stg[PADX(n)] = o_gdn[j * 128 + d] * rinv[j] * nw[d] * mk_silu(z) * sign6144[n];
                }
            } else if (adist) {
                for (int e = lid; e < VAL_DIM; e += WG)
                    stg[PADX(e)] = o_gdn[e] * mk_sigmoid(out1[(e >> 8) * 512 + 256 + (e & 255)]) * sign6144[e];
            } else {
                __local float *cw = scr, *mi = scr + 4192;  // cw [24][nch] when it fits, else per-head max, 1 / sum
                const int nch = pos / ATT_CH + 1;
                const bool cw_slm = N_Q * nch <= 4192;
                for (int h = sg; h < N_Q; h += NSG) {
                    float m = -INFINITY;
                    for (int c = lane; c < nch; c += 16) m = fmax(m, part[((size_t)h * maxch + c) * (2 + HEAD_D)]);
                    m = sub_group_reduce_max(m);
                    float s = 0.0f;
                    for (int c = lane; c < nch; c += 16) {
                        const __global float *pp = part + ((size_t)h * maxch + c) * (2 + HEAD_D);
                        s += exp(pp[0] - m) * pp[1];
                    }
                    s = sub_group_reduce_add(s);
                    if (cw_slm)
                        for (int c = lane; c < nch; c += 16)
                            cw[h * nch + c] = exp(part[((size_t)h * maxch + c) * (2 + HEAD_D)] - m) / s;
                    else if (lane == 0)
                        mi[2 * h] = m, mi[2 * h + 1] = 1.0f / s;
                }
                barrier(CLK_LOCAL_MEM_FENCE);
                for (int e = lid; e < VAL_DIM; e += WG) {
                    const int h = e >> 8, d = e & 255;
                    float s = 0.0f;
                    if (cw_slm)
                        for (int c = 0; c < nch; ++c)
                            s += cw[h * nch + c] * part[((size_t)h * maxch + c) * (2 + HEAD_D) + 2 + d];
                    else
                        for (int c = 0; c < nch; ++c) {
                            const __global float *pp = part + ((size_t)h * maxch + c) * (2 + HEAD_D);
                            s += exp(pp[0] - mi[2 * h]) * mi[2 * h + 1] * pp[2 + d];
                        }
                    stg[PADX(e)] = s * mk_sigmoid(out1[h * 512 + 256 + d]) * sign6144[e];
                }
            }
            barrier(CLK_LOCAL_MEM_FENCE);
            fwht_blocks(act, stg, VAL_DIM / 1024, 1.0f);
            STAMP(0);
            frun(act, L->wo, x, pw, ps);
            STAMP(1);
            fpre(L->wgu, pw, ps);
        }
        gsync(ctr, &tgt);
        // ---- P4: post-attention norm + gate|up
        {
            prologue_norm(act, stg, psum, x, CF32(L->post_norm_s));
            zero_range(out1, 16384);
            STAMP(0);
            frun(act, L->wgu, gu, pw, ps);
            STAMP(1);
            fpre(L->wd, pw, ps);
        }
        gsync(ctr, &tgt);
        // ---- P5: SwiGLU + down into the residual
        {
            // signs of the down input are folded into the up rows
            for (int e = lid; e < FF_DIM; e += WG) stg[PADX(e)] = mk_silu(gu[e]) * gu[FF_DIM + e];
            barrier(CLK_LOCAL_MEM_FENCE);
            fwht_blocks(act, stg, FF_DIM / 1024, 1.0f);
            STAMP(0);
            frun(act, L->wd, x, pw, ps);
            STAMP(1);
            if (l + 1 < nlayers) {
                fpre(M->L[l + 1].w1, pw, ps);
                if (lid < sizeof(layer_t) / 4)
                    ((__local uint *)&Ls[(l + 1) & 1])[lid] = ((const __global uint *)&M->L[l + 1])[lid];
            }
            else if (!(flags & 2)) fpre(M->head, pw, ps);
        }
        gsync(ctr, &tgt);
    }
    if (flags & 2) return;
    // ---- head: final norm + lm_head, then argmax
    prologue_norm(act, stg, psum, x, CF32(M->out_norm));
    STAMP(0);
    frun(act, M->head, logits, pw, ps);
    STAMP(1);
    gsync(ctr, &tgt);
    {
        const int n0 = wg * (VOCAB / G), n1 = wg == G - 1 ? VOCAB : (wg + 1) * (VOCAB / G);
        float best = -INFINITY;
        int bi = 0x7fffffff;
        for (int i = n0 + lid; i < n1; i += WG) {
            const float v = logits[i];
            if (v > best) best = v, bi = i;
        }
        const float wbest = work_group_reduce_max(best);
        const int wbi = work_group_reduce_min(best == wbest ? bi : 0x7fffffff);
        __global uint *am = (__global uint *)M->amax;
        if (lid == 0) {
            am[2 * wg] = as_uint(wbest);
            am[2 * wg + 1] = (uint)wbi;
            volatile __global atomic_uint *tick = (volatile __global atomic_uint *)(io + 32);
            const uint tk = atomic_fetch_add_explicit(tick, 1u, memory_order_acq_rel, memory_scope_device);
            if (tk == tick_base + G - 1) {
                float b = -INFINITY;
                uint id = 0;
                for (int i = 0; i < G; ++i) {
                    const float v = as_float(am[2 * i]);
                    if (v > b) b = v, id = am[2 * i + 1];
                }
                io[1] = id;
                io[64 + pos] = id;
            }
        }
    }
}
