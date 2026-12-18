// Prefill megakernel descriptor (host + device): TernOCL-layout weights and scratch for one prompt.
#ifndef BONSAI_PM_H
#define BONSAI_PM_H
#include "model.h"

#define PM_SFC_STRIDE 65536 /* entries per GEMM in the PM_SFC order table */

typedef struct {
    u64_t b1, s1, bo, so, bgu, sgu, bd, sd;  // int2 codes [K/16][N] + fp16 scales [K/128][N]
    u64_t wab;                               // fp16 [96][5120] alpha|beta (GDN layers)
    u64_t pad;
} pm_layer_t;

typedef struct {
    u64_t X, Aq, SA, XS, out1, ab, QK, Vv, DB, O, Q, gu, toks, ctr, ts, part;  // part: split-K partials
    u64_t sfc;  // PM_SFC: per GEMM, virtual work-group order (m-block << 16 | n-block) along a generalized Hilbert curve
    pm_layer_t L[N_LAYERS];
} pm_t;

#endif
