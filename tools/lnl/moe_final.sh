#!/bin/bash
#SBATCH -p lnl -N1 -t 300 -J moe_final
# Final A/B of MoE variants at fixed tiles: ROUNDS rounds, each runs every variant once (PACE s idle before
# each run, COOL s idle before the first round), median per variant. Same variant syntax as moe_decode.sh /
# moe_prefill.sh, with the tiles in the args, e.g.
#   VARIANTS="int2:int2_moe/build/int2_moe_ocl@--gu,4+1+1,--dn,1+1+1 ..."  (, = space, + = comma) MODE=decode sbatch tools/lnl/moe_final.sh
#   (MODE=prefill: binaries are the *_prefill_ocl drivers, args carry --tile)
source ${TERNOCL:-/data/nfs_home/egeorgan/ternocl_tune_moe/TernOCL}/tools/lnl/common.sh
set -u
MODE=${MODE:-decode}; ROUNDS=${ROUNDS:-5}; COOL=${COOL:-60}; PACE=${PACE:-15}
if [[ $MODE == decode ]]; then T=${T:-1}; SETS=${SETS:-24}; IT=${IT:-20}; else T=${T:-1024}; SETS=${SETS:-8}; IT=${IT:-5}; fi
echo "host=$(hostname) date=$(date -Is) MODE=$MODE T=$T sets=$SETS rounds=$ROUNDS pace=$PACE"
roof
run() { local b=$TOP/$1; shift; (cd $(dirname $b) && $PIN ./$(basename $b) --t $T --dir . --sets $SETS --iters $IT "$@" 2>&1); }
declare -A L GU DN OUT
names=()
for v in $VARIANTS; do names+=(${v%%:*}); done
sleep $COOL
for r in $(seq $ROUNDS); do
  for v in $VARIANTS; do
    name=${v%%:*}; rest=${v#*:}; bin=${rest%%@*}; x=""; [[ $rest == *@* ]] && x=${rest#*@}; x=${x//,/ }; x=${x//+/,}
    sleep $PACE
    [[ $MODE == prefill ]] && x+=" --check 1"
    o=$(run $bin $x); echo "[$r] $name: $(echo "$o" | grep -E 'FAIL' ) $(echo "$o" | tail -1)"
    L[$name]+="$(echo "$o" | grep -oE 'layer [0-9.]+ us' | awk '{print $2}') "
    if [[ $MODE == decode ]]; then
      GU[$name]+="$(echo "$o" | grep -oE 'gate_up [0-9.]+ us' | awk '{print $2}') "
      DN[$name]+="$(echo "$o" | grep -oE 'down [0-9.]+ us' | awk '{print $2}') "
    fi
    OUT[$name]=$o
  done
done
echo "=== SUMMARY ($MODE, T=$T, median of $ROUNDS alternating rounds; roofline $ROOF_GBS GB/s measured, spec $SPEC_GBS GB/s)"
base=""
for n in "${names[@]}"; do
  o=${OUT[$n]}; l=$(med ${L[$n]}); [[ -z $base ]] && base=$l
  if [[ $MODE == decode ]]; then
    gb=$(echo "$o" | grep -oE "layer [0-9.]+ us, [0-9.]+ GiB/s" | awk '{print $2*1e-6*$4*2^30}')
    gub=$(echo "$o" | grep -oE "gate_up [0-9.]+ us \([0-9.]+" | awk '{gsub(/\(/,"",$4); print $2*1e-6*$4*2^30}')
    dnb=$(awk -v a=$gb -v b=$gub 'BEGIN{print a-b}')
    g=$(med ${GU[$n]}); d=$(med ${DN[$n]})
    printf "%-8s | gate_up %7.2f us %s | down %7.2f us %s | layer %7.2f us %s | MiB/layer %.2f | x%.3f vs %s | reps %s\n" \
      $n $g "$(bw $gub $g)" $d "$(bw $dnb $d)" $l "$(bw $gb $l)" $(awk "BEGIN{print $gb/2^20}") $(awk "BEGIN{print $base/$l}") ${names[0]} "${L[$n]}"
  else
    wb=$(echo "$o" | grep -oE "experts [0-9.]+ MiB" | awk '{print $2*2^20}')
    fl=$(awk -v t=$T -v l=$l 'BEGIN{print 2*t*8*3*2048*768/(l*1e-6)/1e12}')
    printf "%-8s | layer %9.1f us | %5.2f TFLOPS | weights %.1f MiB %s | x%.3f vs %s | reps %s\n" \
      $n $l $fl $(awk "BEGIN{print $wb/2^20}") "$(bw $wb $l)" $(awk "BEGIN{print $base/$l}") ${names[0]} "${L[$n]}"
  fi
done
