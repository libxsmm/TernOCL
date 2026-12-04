# bitcos_panel_f16

BITCOS ternary GEMM for **prefill (large M)** as L3-resident int2 panels + fp16 DPAS, the fastest
BITCOS prefill path on the Panther Lake iGPU (36-40 TFLOPS at M = 1024, within ~5% of plain int2
weights).

Per panel of NP columns:
1. `bitcos_to_int2_panel` decodes the BITCOS columns `[p0, p0 + np)` once into an int2 scratch `B2`
   (XeTLA layout, `uint32 [K/16, np]`), K-sliced over slice ranks for parallelism
   ([../common/bitcos_decode8.clh](../common/bitcos_decode8.clh)).
2. `bitcos_panel_gemm_mt` runs int2_fp16_upcvt's large-M GEMM on that panel. B2 is upconverted to
   fp16 in registers and fed to fp16 DPAS. C, scales and epilogue inputs are addressed at column
   `p0 + n`.

B2 is reused from L3 by all row tiles. A is streamed once per panel, so panels are sized to fit L3
(`--panel-mib`, default 6 MiB, balanced over the panels). Why int2 and not fp16 panels: an fp16 panel
that fits L3 is only about 240 columns wide at K = 17408, and re-reading A (35 MB) once per panel
costs at least 9.5 ms. The int2 panel is 8x wider for the same footprint.

`--fp8s` (`-DFP8S`): E4M3 scales in the step-pair layout ([../common/e4m3.clh](../common/e4m3.clh)),
upconverted to fp16 once per column and step.

```bash
make CXX=g++
./build/bitcos_panel_f16_ocl --m 300 --k 17408 --n 5120 --sets 2 --distinct-sets         # validated (+ B2 word check)
./build/bitcos_panel_f16_ocl --m 1024 --k 17408 --n 5120 --fp8s --no-validate
../tools/ptl/bench.sh bitcos_panel_f16 1024 17408 5120 --iters 20
```

The driver rotates A, B, C and the epilogue inputs over sets (`--weights-gib`). Only the B2 scratch
is shared. It reports decode and GEMM device time separately, and their sum.

## Results (M = 1024, z = 0.40, 2026-12-04)

| shape | fp16 scales | E4M3 scales | fused BITCOS fp16 / E4M3 |
| --- | --- | --- | --- |
| gate_up 5120x34816 | 9.31 ms, 39.2 TFLOPS | 9.43 ms, 38.7 | 16.26 / 15.78 ms |
| down 17408x5120 | 4.81 ms, 38.0 | 5.03 ms, 36.3 | 7.54 / 7.22 ms |
| in_proj 5120x16384 | 4.40 ms, 39.1 | 4.40 ms, 39.0 | 6.51 / 6.18 ms |
| out_proj 6144x5120 | 1.61 ms, 40.1 | 1.63 ms, 39.5 | 2.63 / 2.55 ms |

Panel width at M = 1024, 17408x5120: 5120 columns (21 MiB, overflows L3) 5.05 ms; 2560 (10.6 MiB)
4.88; 1280 (5.3 MiB) 4.83; 640 (2.7 MiB) 5.32. The decode takes 0.27-0.29 ms for any M (about 57 GB/s
of BITCOS reads), so the scheme pays from M of a few hundred up.
