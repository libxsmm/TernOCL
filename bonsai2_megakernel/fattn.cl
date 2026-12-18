// Kernel-train prefill attention: fattn_task per sub-group (256 GRF: 16 fp32 O tiles per sub-group)
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#include "model.h"
#include "fattn.clh"
#include "fattn_wg.clh"

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_fattn(const __global float *Q, const __global half *kc, const __global half *vc, __global float *O,
                       int M) {
    const int task = get_group_id(0) * 8 + get_sub_group_id();
    if (task < FATTN_TASKS(M)) fattn_task(Q, kc, vc, O, M, task);
}

// one team (work-group) per (query tile, q-head), longest tiles first
__attribute__((reqd_work_group_size(FATTN_NT * 16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_fattn_wg(const __global float *Q, const __global half *kc, const __global half *vc, __global float *O,
                          int M) {
    __local float slm[FATTN_TEAM_SLM];
    const int nqt = (M + FATTN_QT - 1) / FATTN_QT, task = get_group_id(0);
    fattn_team(Q, kc, vc, O, M, (nqt - 1 - task / N_Q) * FATTN_QT, task % N_Q, get_sub_group_id(), slm);
}
