#!/bin/bash
# Pinned BKM tables of q5_fp16_upcvt (../tools/ptl/bench.sh: E-core 4, PACE s idle per run, >= 1 s warm-up,
# >= 2 GiB of rotating weights for M <= 8, 12 rotating sets for prefill). Tuned flags per shape as in README.md.
#   make CXX=g++ && PACE=6 bash bench.sh [--fp8s]     (--fp8s: E4M3 scales, x 2^-8 per-tensor)
B="$(cd "$(dirname "$0")/.." && pwd)/tools/ptl/bench.sh"
X=""; [[ $1 == --fp8s ]] && X="--fp8s --scale-mul 0.00390625"
gv() {  # M K N -> tuned GEMV flags
  local m=$1 k=$2 n=$3
  if (( k <= 256 )); then echo "--nsg 2 --ls 1"
  elif (( n <= 128 )); then echo "--nsg 1 --ls 16"
  elif (( m >= 4 )); then echo "--nsg 2 --ls 8"
  else echo "--nsg 2 --ls 4"; fi
}
echo "# decode (M = 1, 2, 4)"
for kn in "4096 154880" "8192 4096" "4096 1536" "1536 4096" "4096 512" "4096 128" "4096 64" "4096 32" "128 8192" \
          "256 512"; do
  set -- $kn
  o=""; [[ $2 == 154880 ]] && o="--out-f32"
  for m in 1 2 4; do bash $B q5_fp16_upcvt $m $1 $2 --iters 200 $(gv $m $1 $2) $o $X; done
done
echo "# attn_k_b: 64 heads of 256 x 512, one launch"
for m in 1 4; do bash $B q5_fp16_upcvt $m 256 512 --iters 500 --batch 64 --nsg 4 --ls 1 $X; done
echo "# prefill (M = 1024)"
for kn in "8192 4096 16" "4096 1536 8" "1536 4096 8" "4096 512 8" "4096 128 16"; do
  set -- $kn
  bash $B q5_fp16_upcvt 1024 $1 $2 --mt-m 32 --mt-n 32 --wg-m $3 --wg-n 2 --sets 12 $X
done
