#!/bin/bash
#SBATCH -p lnl -N1 -t 600 -J wls_zsweep
# Step 2: BITCOS GEMV (paper kernel, wls, wls without LUT_T, wls + PFD=2) vs the best int2 GEMVs
# (int2_fp16_upcvt, int2 x int8 DPAS qmode 0/1) on the Arc 140V, 32768 x 16384, M = 1, z sweep.
# Every kernel's tile is tuned per z, then the winners are re-measured alternately REPS times (median).
#   sbatch -o runs/%x_%j.out tools/lnl/gemv_wls_zsweep.sh
source ${TERNOCL:-/data/nfs_home/egeorgan/ternocl_tune_moe/TernOCL}/tools/lnl/common.sh
set -u
N=${N:-32768}; K=${K:-16384}; IT=${IT:-20}; REPS=${REPS:-3}
ZS=${ZS:-"0.30 0.35 0.40 0.45 0.50"}
TILES=${TILES:-"32:1 32:2 32:4 32:8 64:1 64:2 64:4 128:1 128:2 128:4 256:1 256:2"}
WLS="-DLUT_HB -DU2 -DA2D -DNPS -DSLM32 -DLB0 -DSGP -DW16"
echo "host=$(hostname) date=$(date -Is) N=$N K=$K"
roof

ms_gib() { grep -a "Avg dev   time" | sed 's/.*: \([0-9.]*\) ms (.* GFLOPS, \([0-9.]*\) GiB\/s.*/\1 \2/'; }
# bc <variant> <z> <wgn:ls> [extra -D] -> "ms GiB/s"
bc() {
  local w=${3%:*} l=${3#*:} x=${4:-}
  local c="$PIN ./bitcos_fp16_upcvt_ocl --m 1 --n $N --k $K --z $2 --wgn $w --ls $l --iters $IT --no-validate"
  (cd $TOP/bitcos_fp16_upcvt/build && case $1 in
    paper) $c --opts "-DLUT_T $x" ;;
    wls)   $c --sign-il --opts "$WLS -DLUT_T $x" ;;
    wlsnt) $c --sign-il --opts "$WLS $x" ;;
  esac) | ms_gib
}
# i2 <cfg> -> "ms GiB/s" (int2_fp16_upcvt), i8 <qmode> <cfg> (int2 x int8 DPAS, incl. the quant pre-kernel)
i2() { (cd $TOP/int2_fp16_upcvt/build && $PIN ./int2_fp16_upcvt_ocl --m 1 --n $N --k $K $1 --iters $IT --no-validate) | ms_gib; }
i8() { (cd $TOP/int2_via_int2_x_int8_dpas/build && $PIN ./int2_int8_dpas_ocl --m 1 --n $N --k $K --qmode $1 $2 --iters $IT --no-validate) \
       | grep -a "Avg dev   time" | sed 's/.*: \([0-9.]*\) ms (.* GFLOPS, \([0-9.]*\) GiB\/s.*/\1 \2/'; }
lt() { awk "BEGIN{exit !($1 < $2)}"; }

echo "=== int2 tile sweeps (z-independent)"
b2=""; b2t=1e9
for w in 16 32 64 128; do for l in 1 2 4; do for u in 1 2; do
  c="--wgn $w --ls $l --u $u"; read t g <<<"$(i2 "$c")"; echo "int2_upcvt [$c] $t ms $g GiB/s"
  [[ -n "$t" ]] && lt $t $b2t && { b2t=$t; b2="$c"; }
done; done; done
declare -A b8 b8t
for qm in 0 1; do b8[$qm]=""; b8t[$qm]=1e9
  for s in 1 2 4 8; do for l in 1 2 4; do for u in 1 2; do
    c="--nsg $s --ls $l --u $u"; read t g <<<"$(i8 $qm "$c")"; echo "int8_q$qm [$c] $t ms $g GiB/s"
    [[ -n "$t" ]] && lt $t ${b8t[$qm]} && { b8t[$qm]=$t; b8[$qm]="$c"; }
  done; done; done
done
echo "# best int2_upcvt [$b2] $b2t ms | int8 q0 [${b8[0]}] ${b8t[0]} ms | int8 q1 [${b8[1]}] ${b8t[1]} ms"

SUM=()
for z in $ZS; do
  echo "=== z=$z tile sweeps"
  declare -A bt bc_
  for v in paper wls wlsnt; do bt[$v]=1e9; bc_[$v]=""
    for tl in $TILES; do read t g <<<"$(bc $v $z $tl)"; echo "$v z=$z [$tl] $t ms $g GiB/s"
      [[ -n "$t" ]] && lt $t ${bt[$v]} && { bt[$v]=$t; bc_[$v]=$tl; }
    done
  done
  # top-3 wls tiles re-timed with the bitmap prefetch
  bt[wlspf]=1e9; bc_[wlspf]=""
  for tl in ${bc_[wls]} 32:1 64:1 128:1; do read t g <<<"$(bc wls $z $tl -DPFD=2)"; echo "wls+PFD2 z=$z [$tl] $t ms $g GiB/s"
    [[ -n "$t" ]] && lt $t ${bt[wlspf]} && { bt[wlspf]=$t; bc_[wlspf]=$tl; }
  done
  echo "=== z=$z re-measure (REPS=$REPS, PACE=$PACE)"
  declare -A rt rg
  for k in wls wlspf paper wlsnt i2 i8q0 i8q1; do rt[$k]=""; rg[$k]=""; done
  for r in $(seq $REPS); do
    for k in wls i2 i8q0 wlspf paper i8q1 wlsnt; do
      sleep $PACE
      case $k in
        wls|paper|wlsnt) read t g <<<"$(bc $k $z ${bc_[$k]})";;
        wlspf) read t g <<<"$(bc wls $z ${bc_[wlspf]} -DPFD=2)";;
        i2) read t g <<<"$(i2 "$b2")";;
        i8q0) read t g <<<"$(i8 0 "${b8[0]}")";;
        i8q1) read t g <<<"$(i8 1 "${b8[1]}")";;
      esac
      rt[$k]+="$t "; rg[$k]+="$g "
    done
  done
  ti2=$(med ${rt[i2]})
  for k in wls wlspf paper wlsnt i2 i8q0 i8q1; do
    case $k in wls|paper|wlsnt) cfg=${bc_[$k]};; wlspf) cfg="${bc_[wlspf]}+PFD2";; i2) cfg="$b2";; i8q0) cfg="${b8[0]}";; i8q1) cfg="${b8[1]}";; esac
    t=$(med ${rt[$k]}); g=$(med ${rg[$k]})
    line=$(printf "z=%s %-6s %8s ms  %s  x%.3f vs int2_upcvt  [%s]  reps: %s" $z $k $t "$(gib2gb $g)" $(awk "BEGIN{print $ti2/$t}") "$cfg" "${rt[$k]}")
    echo "$line"; SUM+=("$line")
  done
done
echo "=== SUMMARY (roofline $ROOF_GBS GB/s measured, $SPEC_GBS GB/s spec; BITCOS GB/s counts actual (2-z)-bit bytes)"
printf "%s\n" "${SUM[@]}"
