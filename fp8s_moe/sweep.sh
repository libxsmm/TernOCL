#!/bin/bash
# Tile sweeps of fp8s_moe_ocl (BKM: threads pinned to one core after setup, 8 s between runs, 1 s warm-up).
#   ./sweep.sh decode  T gu_fmt [extra args]   gate_up nsg,ls,u x down nsg,ls,u (+ down_sum)
#   ./sweep.sh prefill T gu_fmt [extra args]   gate_up / down tiles mt_m,mt_n,wg_m,wg_n (same row tile mt_m * wg_m)
# Prints one line per point: per-kernel medians and the block time. CPU (pin) via CPU=..., default 4.
mode=$1; T=$2; F=$3; shift 3
cd "$(dirname "$0")/build" || exit 1
CPU=${CPU:-4}
run() {
  sleep 8
  out=$(./fp8s_moe_ocl --t "$T" --gu-fmt "$F" --check 1 --no-neg --pin-cpu "$CPU" "$@" 2>&1)
  echo "$* | $(echo "$out" | grep -E '^  [a-z_]+ ' | awk '{printf "%s %s | ", $1, $2}')$(echo "$out" | grep -oE 'block [0-9.]+ us')"
}
if [ "$mode" = decode ]; then
  for g in 2,8,1 2,4,1 1,8,1 4,4,1 2,4,2 4,2,1; do
    for d in 2,1,2 1,1,1 2,1,1 4,1,1 1,2,1; do run --gu $g --dn $d "$@"; done
  done
  for d in 1,2,1 2,2,1 1,4,1; do run --gu 2,8,1 --dn $d --down-sum "$@"; done
else
  for r in 16,1 32,1 16,2 64,1; do
    m=${r%,*}; w=${r#*,}
    for n in 16,2 16,4 32,1 32,2; do
      run --tile-gu $m,${n%,*},$w,${n#*,} --tile-dn $m,${n%,*},$w,${n#*,} "$@"
    done
    run --tile-gu $m,32,$w,4 --tile-dn $m,32,$w,4 "$@"
  done
fi
