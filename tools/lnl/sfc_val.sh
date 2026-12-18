#!/bin/bash
#SBATCH -p lnl -N1 -t 90 -J sfc_val
# Correctness of the SFC work-group order on every patched i2 x i8 prefill GEMM (sfc on and off), each driver's own
# check: dense = host gold per set, int2/bitcos MoE prefill = --check 1, fp8s_moe = fp64 reference + negative control.
# Non-square tile grids on purpose (20 x 16, 24 x 16, ...). Not pinned: the host references use all cores.
D=int2_via_int2_x_int8_dpas/build/int2_int8_dpas_ocl
I1=int1_via_int2_x_int8_dpas/build/int1_int8_dpas_ocl
BC=bitcos_via_int2_x_int8_dpas/build/bitcos_i8_dpas_ocl
M2=int2_moe/build/int2_moe_prefill_ocl
MB=bitcos_moe/build/bitcos_moe_prefill_ocl
F8=fp8s_moe/build/fp8s_moe_ocl
DA=",--sets,2,--iters,2"
export CASES="i2q0_op_1k|$D|--m,1024,--k,6144,--n,5120,--qmode,0$DA|dense
i2q1_qkv_2k|$D|--m,2048,--k,4096,--n,6144,--qmode,1$DA|dense
i2q0_dn_1k|$D|--m,1000,--k,17408,--n,5120,--qmode,0$DA|dense
i1_op_1k|$I1|--m,1024,--k,6144,--n,5120,--qmode,0$DA|dense
bc_op_1k|$BC|--m,1024,--k,6144,--n,5120$DA|dense
i8q0_t1k|$M2|--t,1024,--int8,0,--tile,8+128+4+2,--y16,--sets,2,--iters,2|moe
i8q0_t4k|$M2|--t,4096,--int8,0,--tile,8+128+4+2,--y16,--sets,2,--iters,2|moe
bc8q0_t1k|$MB|--t,1024,--z,0.40,--int8,0,--tile,32+32+1+4,--y16,--sets,2,--iters,2|moe
f8_i8wg_t2k|$F8|--t,2048,--path,prefill,--gu-fmt,bitcos,--pf-kernel,i8wg,--down-y,--tile-gu,16+32+4+2,--tile-dn,16+64+4+2,--iters,2|fp8s
f8_gui8_t2k|$F8|--t,2048,--path,prefill,--gu-fmt,int1,--pf-kernel,i8wg,--down-y,--gu-i8,--gu-pc,--tile-gu,16+32+4+2,--tile-dn,16+64+4+2,--iters,2|fp8s
f8_panel_t2k|$F8|--t,2048,--path,prefill,--gu-fmt,bitcos,--panel,4,--iters,2|fp8s"
CHECK=1 ROUNDS=1 COOL=0 PACE=2 PIN=env TERNOCL=/data/nfs_home/egeorgan/ternocl_sfc \
    bash /data/nfs_home/egeorgan/ternocl_sfc/tools/lnl/sfc_ab.sh
