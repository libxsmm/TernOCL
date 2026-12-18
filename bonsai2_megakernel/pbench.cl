#include "bonsai.cl"
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pbench(__global float *x, const __global float *ws, __global float *out, int iters, int which) {
    __local half act[FF_DIM];
    __local float stg[FF_DIM + FF_DIM / 16];
    __local float psum[NSG];
    float r = 0.0f;
    for (int i = get_local_id(0); i < FF_DIM; i += WG) stg[i] = x[i % E_DIM];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int it = 0; it < iters; ++it) {
        if (which == 0) r += prologue_norm(act, stg, psum, x, ws);
        else if (which == 1) {
            float s = 0.0f;
            for (int i = get_local_id(0); i < E_DIM; i += WG) { const float v = x[i]; s += v * v; stg[PADX(i)] = v * ws[i]; }
            s = sub_group_reduce_add(s);
            if (get_sub_group_local_id() == 0) psum[get_sub_group_id()] = s;
            barrier(CLK_LOCAL_MEM_FENCE);
            float t = 0.0f;
            for (int i = 0; i < NSG; ++i) t += psum[i];
            r += t;
            barrier(CLK_LOCAL_MEM_FENCE);
        } else if (which == 2) fwht_blocks(act, stg, 5, 1.0f);
        else if (which == 3) fwht_blocks(act, stg, 17, 1.0f);
        else barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (get_local_id(0) == 0) out[get_group_id(0)] = r + (float)act[get_group_id(0)];
}
