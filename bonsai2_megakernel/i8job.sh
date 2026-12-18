#!/bin/bash
# one B70 job: int8 tile sweep, then fp16 vs int8 prefill correctness + timing
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
$W/ternocl_drv/int2_via_int2_x_int8_dpas/sweep60.sh
cd $W/mk
for c in "MK_PF_INT8=-1" "MK_PF_INT8=0" "MK_PF_INT8=1"; do
  for r in 1 2; do env $c N=64 NOREF=1 ./e2e.sh 2>&1 | grep -E "prompt|common|rror" | sed "s/^/[$c] /"; done
done
