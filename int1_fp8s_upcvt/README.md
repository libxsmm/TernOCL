# int1_fp8s_upcvt

[../int1_fp16_upcvt](../int1_fp16_upcvt) with **E4M3 (FP8) scales**: 1-bit weights, fp16/bf16
activations, fp16/bf16 DPAS. The B layout and decode (one predicated `sel` per DPAS register)
are unchanged; only the scales differ. They are read from the step-pair layout of
[../common/e4m3.clh](../common/e4m3.clh) (`[ceil(K/256), N, 2]` bytes, one 16-bit read gives
two 128-K steps of a column) and converted to the activation type once per column and step.

    C[m,n] = DT( epi( sum_k A[m,k] * sgn(B[k,n]) * S[k/128, n] ) ),   bit 0 -> +1, bit 1 -> -1

Weights take 1 bit + 8/128 bits of scale = 1.0625 bits per weight. Kernels:
`int1_fp8s_upcvt_gemm` (GEMV / small M) and `int1_fp8s_upcvt_gemm_mt` (prefill), knobs as in
int1_fp16_upcvt.

```bash
make CXX=g++
./build/int1_fp8s_upcvt_ocl --m 1 --k 17408 --n 5120                    # GEMV, validated
./build/int1_fp8s_upcvt_ocl --m 1024 --k 17408 --n 5120 --mt-m 32 --mt-n 32 --wg-m 4 --wg-n 4 --sets 12
../tools/ptl/bench.sh int1_fp8s_upcvt 1 17408 5120 --iters 200         # pinned BKM timing
```

## Results (Panther Lake iGPU, 2026-12-04; details in [../docs/ptl_xe3_results.md](../docs/ptl_xe3_results.md))

| | fp16 scales (int1_fp16_upcvt) | E4M3 scales |
| --- | --- | --- |
| GEMV M = 1, 4 shapes (% of read roofline) | 93-102% | 91-101%, 3-5% faster in time |
| M = 8 | 28-53% | 26-45%, 3-10% slower |
| GEMM M = 1024 | 42.9-46.5 TFLOPS | 42.3-47.0 TFLOPS |

M = 8 is latency-bound in this kernel (the scale is loaded and converted at the start of each
step, right before its decode); loading it a step ahead, or an int1 variant of the
int2 x int8 DPAS path (86-99% at M = 8 for int2), are the open fixes.
