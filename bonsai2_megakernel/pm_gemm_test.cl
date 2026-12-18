// pm_gemm outside the megakernel, any launch shape (WG = work-group size)
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#define TERNOCL_SELECT_KERNELS
#include "int2_fp16_upcvt.cl"
#include "model.h"
#define NSG (WG / 16)
#include "pm_gemm.clh"

__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pm_gemm_k(const __global char *Aq, const __global ushort *SA, u64_t B, u64_t SB, __global float *C,
                        int accumulate, int M, int N, int K, int cfg, int map) {
#ifdef PM_SLM
    __local float pool[PM_SLM];
    pool[get_local_id(0)] = M;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (pool[(get_local_id(0) + 1) % WG] < 0) C[0] = 0;
#endif
    pm_gemm(Aq, SA, B, SB, C, accumulate, M, N, K, cfg, map, 0);
}
