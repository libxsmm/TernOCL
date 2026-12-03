#!/bin/bash
#SBATCH -p lnl -N1 -t 600 -J moe_prefill
# MoE prefill (T tokens, Qwen3-30B-A3B experts) tile sweep + paced re-measure for variants sharing the
# int2_moe_prefill_ocl CLI/output (--tile mt_m,mt_n,wg_m,wg_n; "| layer X us, Y TFLOPS ... Z GB/s").
#   VARIANTS="int2:int2_moe/build/int2_moe_prefill_ocl i8q0:int2_moe/build/int2_moe_prefill_ocl@--int8,0" \
#   sbatch -o runs/%x_%j.out tools/lnl/moe_prefill.sh
# A variant is name:binary[@extra args, comma = space]; TILES_<name> overrides the tile list of one variant.
source ${TERNOCL:-/data/nfs_home/egeorgan/ternocl_tune_moe/TernOCL}/tools/lnl/common.sh
set -u
T=${T:-1024}; IT=${IT:-5}; SETS=${SETS:-8}; REPS=${REPS:-3}
VARIANTS=${VARIANTS:-"int2:int2_moe/build/int2_moe_prefill_ocl"}
TILES=${TILES:-"16,16,2,4 32,16,1,4 32,16,2,4 32,32,1,4 32,32,2,2 32,32,2,4 32,32,4,2 32,32,1,8 64,16,1,4 64,16,2,2 64,32,1,4 64,32,2,2"}
TILES_I8=${TILES_I8:-"8,128,8,2 8,128,4,2 8,128,4,4 8,128,16,1 8,128,2,4 16,64,4,2 16,64,8,2 8,64,8,2 32,32,4,2 16,128,4,2"}
echo "host=$(hostname) date=$(date -Is) T=$T sets=$SETS"
roof

run() { local b=$TOP/$1; shift; (cd $(dirname $b) && $PIN ./$(basename $b) --t $T --dir . --sets $SETS --iters $IT "$@" 2>&1); }
lay() { grep -oE "layer [0-9.]+ us" | awk '{print $2}'; }
lt() { awk "BEGIN{exit !($1 < $2)}"; }
SUM=()
for v in $VARIANTS; do
  name=${v%%:*}; rest=${v#*:}; bin=${rest%%@*}; x=""; [[ $rest == *@* ]] && x=${rest#*@}; x=${x//,/ }
  tl=$TILES; [[ $x == *--int8* ]] && tl=$TILES_I8; vn=TILES_$name; tl=${!vn:-$tl}
  echo "=== $name ($bin $x)"
  bt=""; btt=1e9
  for c in $tl; do o=$(run $bin $x --tile $c --check 2); t=$(echo "$o" | lay); ok=$(echo "$o" | grep -c PASS)
    echo "$name tile $c $t us pass=$ok"; [[ -n "$t" && $ok == 1 ]] && lt $t $btt && { btt=$t; bt=$c; }; done
  [[ -z "$bt" ]] && { echo "# $name: no passing tile"; continue; }
  L=(); for r in $(seq $REPS); do sleep $PACE; o=$(run $bin $x --tile $bt --check 1); echo "$o" | tail -1; L+=($(echo "$o" | lay)); done
  l=$(med ${L[@]})
  wb=$(echo "$o" | grep -oE "experts [0-9.]+ MiB" | awk '{print $2*2^20}')
  fl=$(awk -v t=$T -v l=$l 'BEGIN{print 2*t*8*3*2048*768/(l*1e-6)/1e12}')
  line=$(printf "%-8s T=%s | layer %9.1f us | %5.2f TFLOPS | weights %s | x48 %.1f ms | tile %s" $name $T $l $fl "$(bw $wb $l)" $(awk "BEGIN{print 48*$l/1e3}") $bt)
  echo "$line"; SUM+=("$line")
done
echo "=== SUMMARY (T=$T, layer = all prefill kernels incl. route/gather/quant/combine; weights = distinct experts' bytes / layer time)"
printf "%s\n" "${SUM[@]}"
