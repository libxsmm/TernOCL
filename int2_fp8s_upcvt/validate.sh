#!/bin/bash
# Validation of the int2 x E4M3-scale GEMV: tiles (SGM, LS, U, wg_n), ragged M, epilogues,
# distinct sets.  bash validate.sh <dir>
cd "$1"; O=./build/int2_fp8s_upcvt_ocl
unset IGC_ShaderDumpEnable IGC_DumpToCustomDir
summ() { grep -a 'max ULP\|max rel' | sed 's/.*max abs diff \([0-9.]*\).*\(ULP\|rel\) diff \([0-9.e-]*\).*pass rate \(.*\)/abs \1 \2 \3 pass \4/' | tr '\n' ' '; }
for c in "1 17408 5120" "1 5120 34816" "1 5120 248320" "1 6144 5120" "1 4096 4096" "1 256 32" \
         "2 5120 14336" "3 256 48" "4 6144 5120" "7 4096 6144" "8 5120 16384" \
         "1 17408 5120 --ls 1 --u 2" "1 17408 5120 --ls 3 --u 2" "1 5120 34816 --wgn 128 --ls 1" \
         "1 5120 34816 --wgn 64 --ls 4 --u 2" "4 4096 4096 --sgm 2" \
         "1 5120 34816 --postop 1" "1 5120 14336 --postop 2" "5 6144 5120 --postop 3" \
         "1 5120 248320 --postop 3 --out-f32" "1 5120 16384 --postop 4" "1 5120 248320 --out-f32"; do
  set -- $c
  o=$($O --m $1 --k $2 --n $3 ${@:4} --iters 3 --sets 2 --distinct-sets 2>&1)
  echo "M=$1 K=$2 N=$3 ${*:4} | $(summ <<<"$o")| $(grep -a 'Validation summary\|error\|failed' <<<"$o" | head -2)"
done
