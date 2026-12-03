#!/bin/bash
#SBATCH -p lnl -N1 -t 600 -J moe_decode
# MoE decode (T tokens, Qwen3-30B-A3B experts) tile sweep + paced re-measure for one or more
# variants that share the int2_moe_ocl CLI/output (--gu/--dn nsg,ls,u, --fused).
#   VARIANTS="int2:int2_moe/build/int2_moe_ocl int2i8:int2_moe/build/int2_moe_ocl@--int8" \
#   sbatch -o runs/%x_%j.out tools/lnl/moe_decode.sh
# A variant is name:binary[@extra args, comma = space]; the binary runs from its own directory.
source ${TERNOCL:-/data/nfs_home/egeorgan/ternocl_tune_moe/TernOCL}/tools/lnl/common.sh
set -u
T=${T:-1}; IT=${IT:-20}; SETS=${SETS:-24}; REPS=${REPS:-3}
VARIANTS=${VARIANTS:-"int2:int2_moe/build/int2_moe_ocl"}
GU=${GU:-"1,1,1 1,1,2 1,2,1 1,2,2 1,4,1 1,4,2 2,1,1 2,1,2 2,2,1 2,2,2 2,4,1 2,4,2 4,1,1 4,1,2 4,2,1 4,2,2 1,8,1 2,8,1"}
DN=${DN:-"1,1,1 1,1,2 1,2,1 1,2,2 1,3,1 1,6,1 2,1,1 2,1,2 2,2,1 2,3,1 4,1,1 4,1,2 4,2,1"}
echo "host=$(hostname) date=$(date -Is) T=$T sets=$SETS"
roof

# run <bin> <args...> -> raw driver output
run() { local b=$TOP/$1; shift; (cd $(dirname $b) && $PIN ./$(basename $b) --t $T --dir . --sets $SETS --iters $IT "$@" 2>&1); }
fld() { grep -oE "$1 [0-9.]+ us" | awk '{print $2}'; }
lt() { awk "BEGIN{exit !($1 < $2)}"; }
SUM=()
for v in $VARIANTS; do
  name=${v%%:*}; rest=${v#*:}; bin=${rest%%@*}; x=""; [[ $rest == *@* ]] && x=${rest#*@}; x=${x//,/ }
  echo "=== $name ($bin $x)"
  run $bin $x | grep -E "check|Tiles|Problem"
  bg=""; bgt=1e9
  for c in $GU; do o=$(run $bin $x --gu $c); t=$(echo "$o" | fld gate_up); ok=$(echo "$o" | grep -c PASS)
    echo "$name gu $c $t us pass=$ok"; [[ -n "$t" && $ok == 1 ]] && lt $t $bgt && { bgt=$t; bg=$c; }; done
  declare -A bd bdt
  for f in sep fused; do bd[$f]=""; bdt[$f]=1e9; ff=""; [[ $f == fused ]] && ff=--fused
    for c in $DN; do o=$(run $bin $x $ff --dn $c); t=$(echo "$o" | fld down); ok=$(echo "$o" | grep -c PASS)
      [[ $f == sep ]] && t=$(awk -v a=$t -v b=$(echo "$o" | fld reduce) 'BEGIN{print a+b}')
      echo "$name dn[$f] $c $t us pass=$ok"; [[ -n "$t" && $ok == 1 ]] && lt $t ${bdt[$f]} && { bdt[$f]=$t; bd[$f]=$c; }; done
  done
  echo "# $name best: gu $bg ($bgt us) | dn ${bd[sep]} (${bdt[sep]} us incl. reduce) | fused ${bd[fused]} (${bdt[fused]} us)"
  sleep ${COOL:-45}  # the back-to-back sweep drains the package power budget
  for f in sep fused; do ff=""; [[ $f == fused ]] && ff=--fused
    L=(); G=(); D=(); for r in $(seq $REPS); do sleep $PACE
      o=$(run $bin $x $ff --gu $bg --dn ${bd[$f]}); echo "$o" | tail -1
      L+=($(echo "$o" | grep -oE "layer [0-9.]+ us" | awk '{print $2}')); G+=($(echo "$o" | fld gate_up)); D+=($(echo "$o" | fld down))
    done
    # bytes per layer from the driver's own GiB/s and time
    gb=$(echo "$o" | grep -oE "layer [0-9.]+ us, [0-9.]+ GiB/s" | awk '{print $2*1e-6*$4*2^30}')
    gub=$(echo "$o" | grep -oE "gate_up [0-9.]+ us \([0-9.]+" | awk '{gsub(/\(/,"",$4); print $2*1e-6*$4*2^30}')
    dnb=$(awk -v a=$gb -v b=$gub 'BEGIN{print a-b}')
    l=$(med ${L[@]}); g=$(med ${G[@]}); d=$(med ${D[@]})
    line=$(printf "%-8s T=%s %-5s | gate_up %7.2f us %s | down%s %7.2f us %s | layer %7.2f us %s | x48 %.2f ms | gu %s dn %s" \
      $name $T $f $g "$(bw $gub $g)" "$([[ $f == fused ]] && echo +sum)" $d "$(bw $dnb $d)" $l "$(bw $gb $l)" $(awk "BEGIN{print 48*$l/1e3}") $bg ${bd[$f]})
    echo "$line"; SUM+=("$line")
  done
done
echo "=== SUMMARY (T=$T, roofline $ROOF_GBS GB/s measured, spec $SPEC_GBS GB/s; layer = gate_up + down + reduce)"
printf "%s\n" "${SUM[@]}"
