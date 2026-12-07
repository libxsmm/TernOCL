#!/bin/bash
# Correctness matrix of q5_fp16_upcvt_ocl: GEMV (M = 1, 2, 4) on every listed shape, GEMM (M = 77 .. 1024), fp16 and
# fp32 output, epilogues, fp16 and E4M3 scales (with a per-tensor power of two), distinct sets against the host gold
# of ggml's Q5_0 numbers; then negative controls (bit 4 of q dropped, one scale for all groups) that must FAIL.
# Exit code != 0 on any failure.   bash validate.sh   (after make CXX=g++)
cd "$(dirname "$0")/build" || exit 1
unset IGC_ShaderDumpEnable IGC_DumpToCustomDir
fail=0
run() {  # expect (PASS|FAIL), driver args
  local want=$1; shift
  o=$(./q5_fp16_upcvt_ocl "$@" --iters 2 --sets 2 --distinct-sets --warm-ms 0 2>&1)
  s=$(grep -a 'Validation summary' <<<"$o")
  got=FAIL; [[ $s == *"2/2 sets PASSED"* ]] && got=PASS
  [[ $want == FAIL ]] && s="negative control: $s"
  [[ $got == "$want" ]] && echo "ok    $* | $s" || { echo "WRONG $* | $s (expected $want)"; fail=1; }
}
# K x N: head, attn_output, MLA q_a / kv_a_mqa / indexer q_b / k / proj, k_b head, linear attention f_a / f_b / beta
for kn in "4096 154880" "8192 4096" "4096 1536" "4096 512" "1536 4096" "4096 128" "4096 32" "256 512" "128 8192" \
          "4096 64"; do
  set -- $kn
  run PASS --m 1 --k $1 --n $2 $([[ $2 == 154880 ]] && echo --out-f32)
  run PASS --m 2 --k $1 --n $2
  run PASS --m 4 --k $1 --n $2
done
run PASS --m 1 --k 4096 --n 154880 --fp8s --scale-mul 0.00390625 --out-f32
run PASS --m 3 --k 640 --n 4112 --fp8s
run PASS --m 8 --k 1536 --n 4096
run PASS --m 1 --k 8192 --n 4096 --postop 2
for mkn in "1024 8192 4096" "512 4096 1536" "512 4096 512" "512 1536 4096" "77 128 48" "200 4224 4112" "256 256 512"; do
  set -- $mkn
  run PASS --m $1 --k $2 --n $3
done
run PASS --m 512 --k 8192 --n 4096 --fp8s --scale-mul 0.00390625
run PASS --m 512 --k 8192 --n 4096 --mt-m 64 --mt-n 32 --wg-m 2 --wg-n 4
run PASS --m 512 --k 8192 --n 4096 --postop 2
# MLA attn_k_b: 64 heads of 256 x 512 in one batched launch
run PASS --m 1 --k 256 --n 512 --batch 64
run PASS --m 4 --k 256 --n 512 --batch 64
run PASS --m 128 --k 256 --n 512 --batch 8
run PASS --m 1 --k 256 --n 512 --batch 64 --fp8s --scale-mul 0.00390625
run FAIL --m 1 --k 256 --n 512 --batch 64 --opts -DDIAG_NO5
run FAIL --m 1 --k 8192 --n 4096 --opts -DDIAG_NO5
run FAIL --m 1 --k 8192 --n 4096 --opts -DDIAG_D0
run FAIL --m 512 --k 8192 --n 4096 --opts -DDIAG_NO5
run FAIL --m 512 --k 8192 --n 4096 --fp8s --opts -DDIAG_D0
exit $fail
