#!/bin/bash
#SBATCH -p lnl -N1 -t 360 -J sfc_perf
# SFC A/B on LNL for the i2 x i8 prefill GEMMs at M / T = 1024, 2048, 4096 (tools/lnl/sfc_ab.sh: alternating, paced,
# median of ROUNDS). SET picks the group (one job each, so every comparison stays inside one job):
#   SET=dense  int2 x int8 upfront (qmode 0), the 11 shapes of int2_via_int2_x_int8_dpas/bench.sh, default tile 8x128 / 8x2
#   SET=dense2 int2 x int8 qmode 1, int1 x int8, BITCOS x int8 (their default tiles), the 27B shapes without lm_head
#   SET=moe    MoE prefill: int2 x int8 (Qwen3-30B-A3B experts, i8q0) and BITCOS x int8 (bc8q0) of the LNL finals,
#              fp8s_moe i8 paths (E = 288, top-8, H = 4096, I = 2048): i8wg + down-y, binary --gu-i8 --gu-pc, --panel 4
#   SET=moe sbatch -o ~/ternocl_sfc_runs/%x_%j.out tools/lnl/sfc_perf.sh
D=int2_via_int2_x_int8_dpas/build/int2_int8_dpas_ocl
I1=int1_via_int2_x_int8_dpas/build/int1_int8_dpas_ocl
BC=bitcos_via_int2_x_int8_dpas/build/bitcos_i8_dpas_ocl
M2=int2_moe/build/int2_moe_prefill_ocl
MB=bitcos_moe/build/bitcos_moe_prefill_ocl
F8=fp8s_moe/build/fp8s_moe_ocl
S8="8B.qkv:4096:6144 8B.o_proj:4096:4096 8B.gate_up:4096:24576 8B.down:12288:4096 8B.lm_head:4096:151680"
S27="27B.gate_up:5120:34816 27B.down:17408:5120 27B.qkvz:5120:16384 27B.out_proj:6144:5120 27B.qkv:5120:14336"
CASES=""
case ${SET:-dense} in
dense)
    for m in ${MS:-1024 2048 4096}; do for sh in $S8 $S27 27B.lm_head:5120:248320; do IFS=: read n k nn <<<"$sh"
        CASES+=" i2q0_${n}_$m|$D|--m,$m,--k,$k,--n,$nn,--qmode,0,--iters,5|dense"; done; done ;;
dense2)
    for m in ${MS:-1024 2048 4096}; do for sh in $S27; do IFS=: read n k nn <<<"$sh"
        CASES+=" i2q1_${n}_$m|$D|--m,$m,--k,$k,--n,$nn,--qmode,1,--iters,5|dense"
        CASES+=" i1q0_${n}_$m|$I1|--m,$m,--k,$k,--n,$nn,--qmode,0,--iters,5|dense"
        CASES+=" bci8_${n}_$m|$BC|--m,$m,--k,$k,--n,$nn,--iters,5|dense"; done; done ;;
moe)
    for t in ${MS:-1024 2048 4096}; do
        CASES+=" i8q0_T$t|$M2|--t,$t,--int8,0,--tile,8+128+4+2,--y16,--sets,8,--iters,5|moe"
        CASES+=" bc8q0_T$t|$MB|--t,$t,--z,0.40,--int8,0,--tile,32+32+1+4,--y16,--sets,8,--iters,5|moe"
        CASES+=" f8i8wg_T$t|$F8|--t,$t,--path,prefill,--gu-fmt,bitcos,--pf-kernel,i8wg,--down-y,--tile-gu,16+32+4+2,--tile-dn,16+64+4+2,--iters,3|fp8s"
        CASES+=" f8gui8_T$t|$F8|--t,$t,--path,prefill,--gu-fmt,int1,--pf-kernel,i8wg,--down-y,--gu-i8,--gu-pc,--tile-gu,16+32+4+2,--tile-dn,16+64+4+2,--iters,3|fp8s"
        CASES+=" f8panel_T$t|$F8|--t,$t,--path,prefill,--gu-fmt,bitcos,--panel,4,--iters,3|fp8s"
    done ;;
esac
export CASES
TERNOCL=/data/nfs_home/egeorgan/ternocl_sfc bash /data/nfs_home/egeorgan/ternocl_sfc/tools/lnl/sfc_ab.sh
