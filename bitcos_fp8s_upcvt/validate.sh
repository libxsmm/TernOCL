#!/bin/bash
# Validation of the BITCOS x E4M3-scale GEMV and M-tiled GEMM: tiles, ragged M, zero densities,
# sign interleave, epilogues, distinct sets.  bash validate.sh <dir>
cd "$1"; O=./build/bitcos_fp8s_upcvt_ocl
unset IGC_ShaderDumpEnable IGC_DumpToCustomDir
summ() { grep -a 'max ULP\|max rel' | sed 's/.*max abs diff \([0-9.]*\).*\(ULP\|rel\) diff \([0-9.e-]*\).*pass rate \(.*\)/abs \1 \2 \3 pass \4/' | tr '\n' ' '; }
for c in "1 16384 32768" "1 16384 32768 --sign-il" "1 17408 5120 --ls 1" "1 17408 5120 --ls 2 --wgn 64" \
         "1 5120 34816 --z 0.10" "1 5120 34816 --z 0.90" "2 5120 14336 --sgm 2" "4 6144 5120" "8 5120 16384" \
         "3 256 48" "1 5120 248320 --out-f32" "1 5120 34816 --postop 1" "1 5120 16384 --postop 4" \
         "1024 17408 5120 --mt-m 32 --mt-n 32" "1024 5120 14336 --mt-m 32 --mt-n 32 --wg-m 4 --wg-n 1" \
         "77 4096 4096 --mt-m 32 --mt-n 32" "129 256 272 --mt-m 32 --mt-n 32" "200 5120 16384 --mt-m 64 --mt-n 16 --wg-m 2 --wg-n 2" \
         "1024 5120 34816 --mt-m 32 --mt-n 32 --z 0.10" "1024 5120 34816 --mt-m 32 --mt-n 32 --z 0.90" \
         "1024 5120 34816 --mt-m 32 --mt-n 32 --sign-il" "300 6144 5120 --mt-m 32 --mt-n 32 --postop 3" \
         "1024 5120 248320 --mt-m 32 --mt-n 32 --out-f32"; do
  set -- $c
  o=$($O --m $1 --k $2 --n $3 ${@:4} --iters 2 --sets 2 --distinct-sets 2>&1)
  echo "M=$1 K=$2 N=$3 ${*:4} | $(summ <<<"$o")| $(grep -a 'Validation summary\|error\|failed' <<<"$o" | head -2)"
done
