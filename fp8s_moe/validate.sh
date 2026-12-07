#!/bin/bash
# Correctness matrix of fp8s_moe_ocl: decode (both gate/up formats, down + reduce and down_sum) and fused prefill,
# each against the fp64 host reference with the negative control. Exit code != 0 on any failure.
#   ./validate.sh            (after make CXX=g++)
cd "$(dirname "$0")/build" || exit 1
fail=0
run() {
  out=$(./fp8s_moe_ocl "$@" --iters 1 --routes 2 --warm-ms 0 2>&1)
  rc=$?
  echo "$out" | grep -E "^check kernels|^negative" | sed "s/^/  /"
  [ $rc -eq 0 ] && echo "PASS  $*" || { echo "FAIL  $*"; fail=1; }
}
for f in int1 bitcos; do
  run --gu-fmt $f --t 1
  run --gu-fmt $f --t 4 --down-sum --dn 1,2,1
  run --gu-fmt $f --t 8 --z 0.10
  run --gu-fmt $f --t 64 --tile-gu 16,16,1,2 --tile-dn 16,32,1,2
  run --gu-fmt $f --t 512
  run --gu-fmt $f --t 300 --e 64 --h 2048 --i 768 --z 0.60
  run --gu-fmt $f --t 512 --panel 4 --tile-gu 32,32,2,4 --tile-dn 32,32,2,4
  run --gu-fmt $f --t 512 --pf-kernel wg --tile-gu 32,16,2,2 --tile-dn 32,32,2,2
  run --gu-fmt $f --t 512 --pf-kernel wg --rank-tab --tile-gu 32,16,2,2 --tile-dn 32,32,2,2
  run --gu-fmt $f --t 512 --pf-kernel i8wg --tile-gu 32,16,2,4 --tile-dn 32,32,2,2
  run --gu-fmt $f --t 700 --pf-kernel i8wg --down-y --tile-gu 16,32,4,2 --tile-dn 16,64,4,2
done
# binary gate/up on s8 x s2 DPAS (../int1_via_int2_x_int8_dpas), own row tiling
run --gu-fmt int1 --t 700 --pf-kernel i8wg --down-y --gu-i8 --tile-gu 16,32,1,4 --tile-dn 16,64,4,2
run --gu-fmt int1 --t 512 --pf-kernel i8wg --gu-i8 --tile-gu 16,32,2,2 --tile-dn 32,32,2,2
run --gu-fmt int1 --t 300 --e 64 --h 2048 --i 768 --pf-kernel i8wg --down-y --gu-i8 --tile-gu 32,32,2,4 --tile-dn 16,64,4,2
run --gu-fmt int1 --t 2048 --pf-kernel i8wg --down-y --gu-i8 --tile-gu 16,32,1,4 --tile-dn 16,64,4,2 --cl-opts "-DPF=0 -DPFA=0"
# one per-column copy of the binary weights for decode, fused prefill and --gu-i8
run --gu-fmt int1 --gu-pc --t 1
run --gu-fmt int1 --gu-pc --t 4 --down-sum --dn 1,2,1
run --gu-fmt int1 --gu-pc --t 512 --tile-gu 32,16,1,4 --tile-dn 32,32,1,4
run --gu-fmt int1 --gu-pc --t 700 --pf-kernel i8wg --down-y --gu-i8 --tile-gu 16,32,1,4 --tile-dn 16,64,4,2
run --gu-fmt int1 --gu-pc --t 300 --e 64 --h 2048 --i 768 --pf-kernel i8wg --down-y --gu-i8 --tile-gu 32,32,2,4 --tile-dn 16,64,4,2
exit $fail
