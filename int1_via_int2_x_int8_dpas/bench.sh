#!/bin/bash
# Pinned BKM tables of int1_via_int2_x_int8_dpas against int1_fp8s_upcvt (fp16 DPAS), E4M3 scales, four 27B
# shapes, M = 1 / 8 / 1024 (tools/ptl/bench.sh: E-core 4, PACE s idle per run, >= 1 s warm-up, rotating sets).
#   make CXX=g++ && make -C ../int1_fp8s_upcvt CXX=g++ && PACE=8 bash bench.sh
B="$(cd "$(dirname "$0")/.." && pwd)/tools/ptl/bench.sh"
for kn in 5120:34816 17408:5120 5120:16384 6144:5120; do
  IFS=: read k n <<<"$kn"
  bash $B int1_fp8s_upcvt 1 $k $n --iters 200
  bash $B int1_via_int2_x_int8_dpas 1 $k $n --iters 200 --qmode 0
  bash $B int1_fp8s_upcvt 8 $k $n --iters 200
  ls=8; [[ $k == 6144 || $k == 17408 ]] && ls=4
  nsg=2; [[ $ls == 4 ]] && nsg=4
  bash $B int1_via_int2_x_int8_dpas 8 $k $n --iters 200 --qmode 0 --nsg $nsg --ls $ls
  bash $B int1_fp8s_upcvt 1024 $k $n --mt-m 32 --mt-n 32 --wg-m 4 --wg-n 4 --sets 12
  t="--mt-m 16 --mt-n 32"; [[ $n == 34816 ]] && t="--mt-m 32 --mt-n 32"
  bash $B int1_via_int2_x_int8_dpas 1024 $k $n $t --wg-m 4 --wg-n 4 --sets 12 --qmode 0
done
