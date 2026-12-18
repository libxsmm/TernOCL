// Shared host/device layout of the Bonsai 2 27B megakernel model descriptor.
#ifndef BONSAI_MODEL_H
#define BONSAI_MODEL_H
#ifndef __OPENCL_VERSION__
#include <CL/cl.h>
typedef cl_ulong u64_t;
typedef cl_int i32_t;
#else
typedef ulong u64_t;
typedef int i32_t;
#endif

#define E_DIM 5120
#define FF_DIM 17408
#define N_LAYERS 64
#define N_HV 48
#define N_HK 16
#define D_S 128
#define QKV_DIM 10240
#define KEY_DIM 2048
#define VAL_DIM 6144
#define N_Q 24
#define N_KV 4
#define HEAD_D 256
#define VOCAB 248320
#define ATT_CH 32
#define ATT_DIST_MIN 8  // decode: from this many key chunks the attention combine is split over all sub-groups (+1 grid sync)
#define PQ2_ROW_BYTES (E_DIM / 128 * 34)

// int2 matrix in tiled + swizzled layout: tile = 8 x 16 uint32 codes (+16 fp16 scales),
// logical tile j = colblock * (K/128) + kstep, stored at (j - j0(t)) * T + t for its sub-group t
typedef struct {
    u64_t B, S;
    i32_t N, K, pad0, pad1;
} mat_t;

typedef struct {
    mat_t w1, wo, wgu, wd;
    u64_t attn_norm, post_norm;
    u64_t attn_norm_s, post_norm_s;  // norm weight * Hadamard sign (5120)
    // gated delta net
    u64_t alpha, beta;  // bf16 [48][5120]
    u64_t conv_w;       // f32 [10240][4]
    u64_t ssm_a, dt_bias, ssm_norm;
    u64_t state;       // f32 [48][128 k][128 v]
    u64_t conv_state;  // f32 [2][3][10240] ping-pong
    // full attention
    u64_t q_norm, k_norm;
    u64_t kcache, vcache;  // f16 [maxpos][4][256]
    i32_t is_attn, attn_idx, pad0, pad1;
} layer_t;

typedef struct {
    layer_t L[N_LAYERS];
    mat_t head;
    u64_t tok_embd;  // raw PQ2_0 rows
    u64_t out_norm;  // output_norm * sign5120
    u64_t sign5120, sign6144, sign17408;
    u64_t x;       // f32 [5120] residual stream
    u64_t out1;    // f32 [16384] in-projection output
    u64_t ab;      // f32 [96] alpha | beta
    u64_t o_gdn;   // f32 [6144]
    u64_t gu;      // f32 [34816]
    u64_t logits;  // f32 [VOCAB]
    u64_t part;    // f32 [24][maxch][2 + 256]
    u64_t amax;    // [G] (float, int)
    u64_t io;      // uint: [0] token in, [1] token out, [16] barrier ctr, [32] ticket
    i32_t maxpos, maxch, pad0, pad1;
} model_t;

#endif
