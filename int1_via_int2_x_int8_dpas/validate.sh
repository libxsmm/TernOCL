#!/bin/bash
# Correctness matrix of int1_int8_dpas_ocl (E4M3 scales unless noted): GEMV (M = 1, 8), GEMM (tuned tiles), ragged
# shapes, both A quantization modes, DT scales, distinct sets against the host gold; then negative controls (a build
# without the 1-bit expansion must FAIL). Exit code != 0 on any failure.   bash validate.sh   (after make CXX=g++)
cd "$(dirname "$0")/build" || exit 1
unset IGC_ShaderDumpEnable IGC_DumpToCustomDir
fail=0
run() {  # expect (PASS|FAIL), driver args
  local want=$1; shift
  o=$(./int1_int8_dpas_ocl "$@" --iters 2 --sets 2 --distinct-sets --warm-ms 0 2>&1)
  s=$(grep -a 'Validation summary' <<<"$o")
  got=FAIL; [[ $s == *"2/2 sets PASSED"* ]] && got=PASS
  [[ $want == FAIL ]] && s=$(grep -a 'Validation summary' <<<"$o" | sed 's/^/negative control: /')
  [[ $got == "$want" ]] && echo "ok    $* | $s" || { echo "WRONG $* | $s (expected $want)"; fail=1; }
}
T="--mt-m 16 --mt-n 32 --wg-m 4 --wg-n 4"
for qm in 0 1; do
  for kn in "5120 34816" "17408 5120" "5120 16384" "6144 5120"; do
    set -- $kn
    run PASS --m 1 --k $1 --n $2 --qmode $qm
    run PASS --m 8 --k $1 --n $2 --qmode $qm --nsg 2 --ls 8
    run PASS --m 1024 --k $1 --n $2 --qmode $qm $T
  done
  run PASS --m 8 --k 6144 --n 5120 --qmode $qm --nsg 4 --ls 4
  run PASS --m 1024 --k 5120 --n 34816 --qmode $qm --mt-m 32 --mt-n 32 --wg-m 4 --wg-n 4
  run PASS --m 77 --k 128 --n 48 --qmode $qm
  run PASS --m 129 --k 256 --n 272 --qmode $qm
  run PASS --m 200 --k 4224 --n 4112 --qmode $qm $T
  run PASS --m 3 --k 640 --n 4112 --qmode $qm
done
run PASS --m 1024 --k 5120 --n 16384 --qmode 0 $T --opts "-DPF=0 -DPFA=0"
run PASS --m 1024 --k 5120 --n 16384 --qmode 0 $T --sb-dt
run PASS --m 8 --k 5120 --n 16384 --qmode 0 --sb-dt
run PASS --m 1024 --k 5120 --n 16384 --qmode 0 $T --dtype bf16
run PASS --m 8 --k 5120 --n 16384 --qmode 0 --postop 1
run FAIL --m 8 --k 5120 --n 16384 --qmode 0 --opts -DDIAG_NOEXP
run FAIL --m 1024 --k 5120 --n 16384 --qmode 0 $T --opts -DDIAG_NOEXP
exit $fail
