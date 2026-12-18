#!/bin/bash
# tuned int8 tiles: correctness + timing, then kernel breakdown (int8 and fp16 prefill)
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
cd $W/mk
for c in "MK_PF_INT8=0" "MK_PF_INT8=0" "MK_PF_INT8=-1"; do
  env $c N=64 NOREF=1 ./e2e.sh 2>&1 | grep -E "prompt|common|rror" | sed "s/^/[$c] /"
done
N=256 ./final.sh 2>&1 | tail -4
for c in "MK_PF_INT8=0" "MK_PF_INT8=-1"; do
  echo "== $c"; env $c ./upf.sh > /dev/null 2>&1
  f=$(ls out/ut/u* | head -1); awk '/Device Timing Summary/{f=1} f' $f | sed 's/  */ /g' | cut -d, -f1-3 | sed -n 7,22p
done
