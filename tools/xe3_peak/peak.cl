// Xe compute-peak probes:
//   dpas_f16 / dpas_s8 / dpas_s8s2  register-only DPAS chains (NC independent accumulators per thread)
//   f16_gemm_mt                     dense fp16 x fp16 GEMM, A [M,K] and B [K,N] row-major from memory
//                                   (B through the VNNI-transform 2D block read), fp32 acc, fp16 C
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

#ifndef NC
#define NC 8
#endif

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dpas_f16(const __global int *in, __global float *out, int iters) {
    const int lane = get_sub_group_local_id();
    short8 a[2];
    int8 b[2];
    for (int i = 0; i < 2; ++i) {
        a[i] = as_short8(vload4(i, in + 64 + lane * 8));
        b[i] = vload8(i, in + 128 + lane * 16);
    }
    float8 acc[NC];
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int it = 0; it < iters; ++it)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = intel_sub_group_f16_f16_matrix_mad_k16(a[c & 1], b[(c >> 1) & 1], acc[c]);
    float8 s = 0.0f;
    for (int c = 0; c < NC; ++c) s += acc[c];
    vstore8(s, get_global_id(0), out);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dpas_s8(const __global int *in, __global float *out, int iters) {
    const int lane = get_sub_group_local_id();
    short8 a[2];
    int8 b[2];
    for (int i = 0; i < 2; ++i) {
        a[i] = as_short8(vload4(i, in + 64 + lane * 8));
        b[i] = vload8(i, in + 128 + lane * 16);
    }
    int8 acc[NC];
    for (int c = 0; c < NC; ++c) acc[c] = 0;
    for (int it = 0; it < iters; ++it)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = intel_sub_group_i8_i8_matrix_mad_k32(a[c & 1], b[(c >> 1) & 1], acc[c]);
    int8 s = 0;
    for (int c = 0; c < NC; ++c) s += acc[c];
    vstore8(convert_float8(s), get_global_id(0), out);
}

__attribute__((intel_reqd_sub_group_size(16)))
__kernel void dpas_s8s2(const __global int *in, __global float *out, int iters) {
    const int lane = get_sub_group_local_id();
    short8 a[2];
    int2 b[2];
    for (int i = 0; i < 2; ++i) {
        a[i] = as_short8(vload4(i, in + 64 + lane * 8));
        b[i] = vload2(i, in + 128 + lane * 4);
    }
    int8 acc[NC];
    for (int c = 0; c < NC; ++c) acc[c] = 0;
    for (int it = 0; it < iters; ++it)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = intel_sub_group_i8_i2_matrix_mad_k32(a[c & 1], b[(c >> 1) & 1], acc[c]);
    int8 s = 0;
    for (int c = 0; c < NC; ++c) s += acc[c];
    vstore8(convert_float8(s), get_global_id(0), out);
}

#ifndef MT_M
#define MT_M 32
#endif
#ifndef MT_N
#define MT_N 32
#endif
#ifndef WG_M
#define WG_M 4
#endif
#ifndef WG_N
#define WG_N 4
#endif
#define MB (MT_M / 8)
#define NB (MT_N / 16)
#define AR (MT_M % 32 == 0 ? 32 : (MT_M % 16 == 0 ? 16 : 8))
#if AR == 32
#define A_READ intel_sub_group_2d_block_read_16b_32r16x2c
#elif AR == 16
#define A_READ intel_sub_group_2d_block_read_16b_16r16x2c
#else
#define A_READ intel_sub_group_2d_block_read_16b_8r16x2c
#endif

// GSW > 0: 1D dispatch, GSW consecutive work-groups walk M under one N tile (B shared in L3), groups advance in N
#ifndef GSW
#define GSW 0
#endif

// a sub-group computes MT_M x MT_N; per K32: MT_M/AR A reads (AR rows x 32 K), NB x 2 VNNI B reads (16 K x 16 cols)
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * WG_N * WG_M, 1, 1)))
__kernel void f16_gemm_mt(const __global ushort *A, const __global ushort *B, __global ushort *C, int M, int N, int K) {
    const int sg = get_sub_group_id();
#if GSW > 0
    const int nm = (M + WG_M * MT_M - 1) / (WG_M * MT_M), pid = get_group_id(0);
    const int nn = (N + WG_N * MT_N - 1) / (WG_N * MT_N);
    const int first = pid / (GSW * nn) * GSW, gsz = min(nm - first, GSW), r = pid % (GSW * nn);
    const int gm = first + r % gsz, gn = r / gsz;
#else
    const int gm = get_group_id(1), gn = get_group_id(0);
#endif
    const int m0 = (gm * WG_M + sg / WG_N) * MT_M;
    const int n0 = (gn * WG_N + sg % WG_N) * MT_N;
    float8 acc[MB][NB];
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) acc[i][j] = 0.0f;
    for (int k = 0; k < K; k += 32) {
        ushort a[MT_M / AR][2 * AR];
        for (int i = 0; i < MT_M / AR; ++i)
            A_READ((__global void *)A, K * 2, M, K * 2, (int2)(k, m0 + AR * i), a[i]);
        uint b[NB][2][8];
        for (int j = 0; j < NB; ++j)
            for (int h = 0; h < 2; ++h)
                intel_sub_group_2d_block_read_transform_16b_16r16x1c((__global void *)B, N * 2, K, N * 2,
                        (int2)(n0 + 16 * j, k + 16 * h), b[j][h]);
#pragma unroll
        for (int h = 0; h < 2; ++h)
            for (int j = 0; j < NB; ++j)
                for (int i = 0; i < MB; ++i)
                    acc[i][j] = intel_sub_group_f16_f16_matrix_mad_k16(
                            as_short8(vload8(0, &a[i / (AR / 8)][h * AR + 8 * (i % (AR / 8))])),
                            as_int8(vload8(0, b[j][h])), acc[i][j]);
    }
    for (int i = 0; i < MB; ++i)
        for (int j = 0; j < NB; ++j) {
            ushort o[8];
            for (int r = 0; r < 8; ++r) o[r] = as_ushort(convert_half(acc[i][j][r]));
            intel_sub_group_2d_block_write_16b_8r16x1c((__global void *)C, N * 2, M, N * 2, (int2)(n0 + 16 * j, m0 + 8 * i), o);
        }
}
