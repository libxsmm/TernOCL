#!/bin/bash
#SBATCH -p lnl -N1 -t 360 -J sfc_ab
# A/B of the SFC work-group order of the i2 x i8 prefill GEMMs (TERNOCL_CL_OPTS=-DSFC) against the default dispatch
# order, per the LNL BKM: one job, every case run off/on alternately (order flipped every round), PACE s idle before
# each run, COOL s before the first round, host pinned to E-core 4, device-event times, median of ROUNDS.
#   CASES="name|binary|args|kind ..." (args: comma = space, + = comma)   kind: dense | moe | fp8s
#   CASES=... ROUNDS=3 sbatch -o runs/%x_%j.out tools/lnl/sfc_ab.sh
# dense: total = "Avg dev time" (quant + GEMM), gemm = "Avg dev gemm" (ms)
# moe:   total = layer (all kernels), gemm = up + gate + down kernels (us)
# fp8s:  total = block, gemm = the gate/up + down kernels (us)
source ${TERNOCL:-/data/nfs_home/egeorgan/ternocl_sfc}/tools/lnl/common.sh
set -u
ROUNDS=${ROUNDS:-3}; COOL=${COOL:-30}; PACE=${PACE:-12}; CHECK=${CHECK:-0}
echo "host=$(hostname) date=$(date -Is) rounds=$ROUNDS pace=$PACE check=$CHECK"
roof >/dev/null; echo "# read roofline $ROOF_GBS GB/s"

run() {  # sfc kind binary args...  (fp8s_moe pins itself after its multi-threaded setup: --pin-cpu 4)
    local s=$1 k=$2 b=$TOP/$3 p=$PIN; shift 3
    [[ $k == fp8s ]] && p=env && set -- "$@" --pin-cpu 4
    (cd $(dirname $b) && TERNOCL_CL_OPTS=$([[ $s == 1 ]] && echo -DSFC) $p ./$(basename $b) "$@" 2>&1)
}
metric() {  # kind < output -> "total gemm ok"
    awk -v k=$1 '
        /FAILED at set|CHECK FAILED/ || (k == "moe" && / FAIL$/) { bad = 1 }
        k == "dense" && /Avg dev   time:/ { t = $4 }
        k == "dense" && /Avg dev   gemm:/ { g = $4 }
        k == "moe" { for (i = 1; i < NF; ++i) { if ($i == "layer") t = $(i + 1);
                       if ($i == "up" || $i == "gate" || $i == "down") g += $(i + 1) } }
        k == "fp8s" && /^RESULT/ { for (i = 1; i < NF; ++i) if ($i == "block") t = $(i + 1) }
        k == "fp8s" && /^  [a-z]/ && /us$/ && ($1 ~ /gate|up|down|gemm/) { g += $2 }
        END { printf "%s %s %d\n", t == "" ? "NA" : t, g == "" ? "NA" : g, !bad }'
}
declare -A T G
names=()
for c in $CASES; do names+=(${c%%|*}); done
sleep $COOL
for r in $(seq $ROUNDS); do
    for c in $CASES; do
        IFS="|" read name bin args kind <<<"$c"; args=${args//,/ }; args=${args//+/,}
        [[ $CHECK == 1 || $kind == fp8s ]] || { [[ $kind == dense ]] && args+=" --no-validate"; }
        [[ $CHECK == 1 && $kind == moe ]] && args+=" --check 1"
        order="0 1"; ((r % 2 == 0)) && order="1 0"
        for s in $order; do
            sleep $PACE
            o=$(run $s $kind $bin $args); read t g ok < <(echo "$o" | metric $kind)
            v=$(echo "$o" | grep -E "Validation summary| (PASS|FAIL)$" | tr '\n' ' ')
            echo "[$r] $name sfc=$s total $t gemm $g ok=$ok $v"
            [[ $t == NA ]] && echo "$o" | tail -5
            T[$name,$s]+="$t "; G[$name,$s]+="$g "
        done
    done
done
echo "=== SUMMARY (median of $ROUNDS alternating rounds; speedup = default / SFC)"
printf "%-30s %12s %12s %8s | %12s %12s %8s\n" case total_off total_sfc x gemm_off gemm_sfc x
for n in "${names[@]}"; do
    t0=$(med ${T[$n,0]}); t1=$(med ${T[$n,1]}); g0=$(med ${G[$n,0]}); g1=$(med ${G[$n,1]})
    printf "%-30s %12s %12s %8s | %12s %12s %8s\n" $n $t0 $t1 $(awk "BEGIN{printf \"%.3f\", $t0/$t1}") \
        $g0 $g1 $(awk "BEGIN{printf \"%.3f\", $g0/$g1}")
done
