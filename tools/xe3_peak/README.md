# xe3_peak

Compute-peak probes for the Xe3 iGPU ([peak.cl](peak.cl), [peak.cpp](peak.cpp)):

* `--dpas`: register-only DPAS chains (8 independent accumulators per thread, 4 threads per XVE),
  slope timing t(2I) - t(I), for fp16, s8 x s8 and s8 x s2.
* `--gemm M N K [--mt-m --mt-n --wg-m --wg-n --opts -DGSW=g]`: naive dense fp16 x fp16 GEMM from memory
  (A and row-major B via the VNNI-transform 2D read), sampled host check. Not a tuned baseline; use
  oneDNN's benchdnn (`--matmul --engine=gpu --cold-cache=all`) for that.

```bash
make CXX=g++ && ./build/peak --dpas
```

Panther Lake iGPU (80 EUs = 10 Xe cores, 2.4 GHz):

| DPAS | measured | per clock and Xe core |
| --- | --- | --- |
| fp16 | 49.0 TFLOPS | 2043 flop |
| s8 x s8 | 98.1 TOPS | 4087 op |
| s8 x s2 | 98.1 TOPS | 4087 op |

Machine balance: 49 TFLOPS / 77 GB/s is about 636 flop per DRAM byte.
