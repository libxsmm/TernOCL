#!/bin/bash
# oneDNN reference on the same shapes (benchdnn matmul, GPU, cold cache, host thread on E-core 4, PACE s idle per
# run): fp16 activations, fp16 output, weights
#   f16       dense fp16 (the bytes of the bf16 tensors)
#   s8 row    int8, one fp16 scale per output channel
#   s4 g128   int4, fp16 scales per 128 K x output channel
#   s4 g32    int4, fp16 scales per 32 K (Q5_0's group size)
# Prints the benchdnn average time per shape and arm.
#   BENCHDNN=~/egeorgan/onednn/build/tests/benchdnn/benchdnn PACE=4 bash onednn_ref.sh
BD=${BENCHDNN:-$HOME/egeorgan/onednn/build/tests/benchdnn/benchdnn}
cd "$(dirname "$BD")" || exit 1
arm() {  # name, benchdnn args...
  local name=$1; shift
  sleep ${PACE:-4}
  t=$(taskset -c 4 "$BD" --matmul --engine=gpu --mode=P --cold-cache=all --attr-fpmath=f16:true "$@" 2>&1 |
      grep -aoE 'avg\(ms\):[0-9.]+' | tail -1 | cut -d: -f2)
  printf "  %-8s %10s ms\n" "$name" "${t:-n/a}"
}
run() {  # problem (benchdnn MxK:KxN, optionally with a batch dim)
  echo "$1"
  arm f16 --dt=f16:f16:f16 "$1"
  arm "s8 row" --dt=f16:s8:f16 --attr-scales=wei:per_oc:f16 "$1"
  arm "s4 g128" --dt=f16:s4:f16 --attr-scales=wei:per_ocic:f16:128x1 "$1"
  arm "s4 g32" --dt=f16:s4:f16 --attr-scales=wei:per_ocic:f16:32x1 "$1"
}
echo "# decode (M = 1, 4)"
for kn in "4096 154880" "8192 4096" "4096 1536" "1536 4096" "4096 512" "4096 128" "128 8192"; do
  set -- $kn
  for m in 1 4; do run "${m}x$1:$1x$2"; done
done
run "64x1x256:64x256x512"
echo "# prefill (M = 1024)"
for kn in "8192 4096" "4096 1536" "1536 4096" "4096 512"; do
  set -- $kn
  run "1024x$1:$1x$2"
done
