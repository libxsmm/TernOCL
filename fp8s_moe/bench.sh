#!/bin/bash
# Benchmark of fp8s_moe_ocl at the tuned tiles (Panther Lake Xe3 iGPU) for both gate/up formats: decode T = 1, 2, 4, 8
# and fused prefill T = 512, 2048. BKM: threads pinned to one core after setup (CPU, default 4), 10 s between runs,
# 1 s warm-up over the rotating routing sets, fp64 check + negative control before timing. PEAK = measured read
# roofline in GB/s for the % column (default 79.5).
#   ./bench.sh [extra args]
cd "$(dirname "$0")/build" || exit 1
CPU=${CPU:-4}
PEAK=${PEAK:-79.5}
run() {
  sleep 10
  ./fp8s_moe_ocl --pin-cpu "$CPU" --peak "$PEAK" "$@" 2>&1 | grep -E "^check kernels|^negative|^RESULT"
}
for T in 1 2 4 8; do
  run --t $T --gu-fmt int1 --iters 50 --gu 2,8,1 --dn 2,1,2 "$@"
  run --t $T --gu-fmt bitcos --iters 50 --gu 2,4,1 --dn 1,1,1 "$@"
done
run --t 512 --gu-fmt int1 --iters 10 --tile-gu 32,16,1,4 --tile-dn 32,32,1,4 "$@"
run --t 512 --gu-fmt bitcos --iters 10 --tile-gu 16,32,1,4 --tile-dn 16,32,1,4 "$@"
run --t 2048 --gu-fmt int1 --iters 5 --tile-gu 32,16,1,2 --tile-dn 32,32,1,4 "$@"
run --t 2048 --gu-fmt bitcos --iters 5 --tile-gu 32,16,1,4 --tile-dn 32,32,1,4 "$@"
