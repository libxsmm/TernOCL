# Panther Lake (Xe3) iGPU: BKM, kernels and results

Ternary / 1-bit weight GEMV, GEMM and MoE kernels on the Panther Lake iGPU (device 0xb08f, 80 EUs =
10 Xe cores, 2.4 GHz), Core Ultra 5 338H, 2x DDR5-5600 (spec 89.6 GB/s), Ubuntu 26.04,
intel-opencl-icd 26.05 / IGC 2.28. fp16 activations, z = 0.40 for BITCOS. Measured 2026-12-03/04.

## Machine limits

| | measured | how |
| --- | --- | --- |
| DRAM read roofline | 74.1 GiB/s (79.5 GB/s), 128 MiB buffers | [../tools/lnl/bw_probe.cpp](../tools/lnl/bw_probe.cpp), random fill (Xe3 compresses constant buffers, a constant fill reads ~295 GB/s) |
| fp16 DPAS | 49.0 TFLOPS (2048 flop/clk/Xe core) | [../tools/xe3_peak](../tools/xe3_peak) |
| s8 x s8 and s8 x s2 DPAS | 98.1 TOPS | same |
| fp16 matmul, oneDNN (jit:gemm, cold cache), 1024x17408x5120 | 9.73 ms, 18.8 TFLOPS | benchdnn built from source with DNNL_GPU_RUNTIME=OCL |

Machine balance is about 636 flop per DRAM byte, about 2x an H100.

## BKM (benchmarking)

* Host thread pinned to E-core 4 (`taskset -c 4`), 10 s idle before each run (`PACE`), at least 1 s of
  warm-up over all rotating sets in every driver (`--warm-ms`), device-event timing.
* Rotating buffers: GEMV weights over at least 2 GiB of distinct sets. GEMM A, B and C over 12 sets
  (`--sets 12`). The panel and fused-MoE drivers rotate all inputs and outputs and share only their
  scratch.
* Times include the quantization / decode pre-kernels. GEMV and small M are reported as % of the read
  roofline with actual bytes (BITCOS drivers also print an "int2-equivalent" GiB/s; do not use it).
  GEMMs are reported in TFLOPS.
* Validate every configuration (`--sets 2 --distinct-sets`, unpinned: the OpenMP host gold) before
  timing it.
* One measurement: [../tools/ptl/bench.sh](../tools/ptl/bench.sh)
  `<variant> <M> <K> <N> [driver args]`.
* Kernel analysis: `IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=<dir> ocloc compile -file X.cl
  -device 0xb08f -options "..."`. Check spill size, DPAS count and the instruction mix before
  attributing a slowdown.

## Kernels (all validated against host gold)

| variant | decode / GEMV | prefill GEMM |
| --- | --- | --- |
| [int2_fp16_upcvt](../int2_fp16_upcvt) | int2 -> fp16 `sel`, fp16 DPAS | same, tile 32x32 / WG 4x4 |
| [int2_fp8s_upcvt](../int2_fp8s_upcvt) (E4M3 scales) | `-DGEMV_SEL` (upconverted scale + `sel`) or FP8-domain decode | upconverted scale + `sel` (parity with fp16 scales) |
| [int2_via_int2_x_int8_dpas](../int2_via_int2_x_int8_dpas) (`--fp8s`) | int8 A upfront (`--qmode 0`), s8 x s2 DPAS | same, tile 32x32 / WG 4x4 |
| [int1_fp16_upcvt](../int1_fp16_upcvt), [int1_fp8s_upcvt](../int1_fp8s_upcvt) | 1-bit `sel` per register | same |
| [bitcos_fp16_upcvt](../bitcos_fp16_upcvt) | `wls` GEMV (M = 1), default kernel for M > 1 | fused GEMM (slower than panel) |
| [bitcos_fp8s_upcvt](../bitcos_fp8s_upcvt) | FP8 mask-LUT decode | fused GEMM |
| [bitcos_panel_f16](../bitcos_panel_f16) (`--fp8s`) | - | BITCOS -> int2 L3 panels + fp16 DPAS (best BITCOS prefill) |
| [int2_moe_fused](../int2_moe_fused) | - | fused gate+up, combine in down's epilogue |

E4M3 scales everywhere use the **step-pair layout** `[ceil(K/256), N, 2]`
([../common/e4m3.clh](../common/e4m3.clh)): a 1-byte read per 128-K step made the compute-bound GEMMs
1.6x slower; with pairs they read the same 16-bit message as fp16 scales.

## Results: four 27B shapes (K x N), M = 1 / 8 / 1024

gate_up 5120x34816, down 17408x5120, in_proj 5120x16384, out_proj 6144x5120. Ranges are over the four
shapes; per-shape tables are in the variant READMEs and below.

| variant | scales | GEMV M = 1, % roofline | M = 8, % roofline | GEMM M = 1024, TFLOPS |
| --- | --- | --- | --- | --- |
| int2 via fp16 DPAS | fp16 | 95-101% | 41-60% | 40.1-42.4 |
| int2 via fp16 DPAS | E4M3 | 92-101% | 38-54% | 40.4-41.8 |
| int2 via s8 x s2 DPAS, upfront quant | fp16 | 96-100% | 86-97% | 41.7-58.7 |
| int2 via s8 x s2 DPAS, upfront quant | E4M3 | 98-102% | 87-99% | 39.4-55.7 |
| int2 via s8 x s2 DPAS, in-kernel quant | fp16 / E4M3 | 95-102% | 71-84% | 21.3-37.3 |
| int1 via fp16 DPAS | fp16 | 93-102% | 28-53% | 42.9-46.5 |
| int1 via fp16 DPAS | E4M3 | 91-101% | 26-45% | 42.3-47.0 |
| BITCOS GEMV / panel GEMM | fp16 | 93-99% | 72-85% (2 shapes) | 38.0-40.1 |
| BITCOS GEMV / panel GEMM | E4M3 | 94-98% | 71-81% (2 shapes) | 36.3-39.5 |
| BITCOS fused GEMM | fp16 / E4M3 | - | - | 22.5-26.4 / 23.1-27.8 |

Per shape, times in ms (GEMM M = 1024):

| shape | int2 fp16 DPAS fp16 / E4M3 | int2 s8xs2 upfront fp16 / E4M3 | int1 fp16 / E4M3 | BITCOS panel fp16 / E4M3 |
| --- | --- | --- | --- | --- |
| gate_up | 9.04 / 8.80 | 6.45 / 6.63 | 8.14 / 8.01 | 9.31 / 9.43 |
| down | 4.49 / 4.51 | 4.38 / 4.63 | 4.26 / 4.31 | 4.81 / 5.03 |
| in_proj | 4.28 / 4.23 | 3.05 / 3.09 | 3.84 / 3.78 | 4.40 / 4.40 |
| out_proj | 1.52 / 1.54 | 1.10 / 1.17 | 1.39 / 1.37 | 1.61 / 1.63 |

GEMV M = 1, ms (fp16 / E4M3 scales):

| shape | int2 fp16 DPAS | int2 s8xs2 upfront | int1 | BITCOS |
| --- | --- | --- | --- | --- |
| gate_up | 0.591 / 0.576 | 0.598 / 0.583 | 0.311 / 0.297 | 0.491 / 0.478 |
| down | 0.311 / 0.312 | 0.302 / 0.297 | 0.170 / 0.164 | 0.255 / 0.244 |
| in_proj | 0.295 / 0.286 | 0.284 / 0.280 | 0.157 / 0.149 | 0.242 / 0.239 |
| out_proj | 0.111 / 0.111 | 0.110 / 0.107 | 0.059 / 0.056 | 0.094 / 0.089 |

### What we learned

* **Decode (M = 1)** runs at the DRAM limit in every variant. Time follows bytes: int1 is about 1.9x
  faster than int2, BITCOS 18-22% faster than int2. E4M3 scales save 1-5% (half the scale bytes).
* **Small M (M = 8)** is decode-bound in the fp16 DPAS kernels (int2 41-60%, int1 26-53%). Upfront
  int8 quantization with s8 x s2 DPAS keeps 86-99% of the roofline: the best small-M path.
* **Prefill:**
  * int2 via s8 x s2 DPAS with upfront quantization is the fastest: 55-59 TFLOPS, above the fp16 DPAS
    peak, on three shapes. down (K = 17408) reaches 41.7.
  * The fp16 DPAS kernels sit at 82-96% of the fp16 peak.
  * BITCOS reaches 36-40 TFLOPS only through the L3 panel scheme (1.5-1.7x over the fused BITCOS GEMM).
* **E4M3 scales** are free in the fp16 DPAS GEMMs once read as step pairs and upconverted once per
  column and step. The FP8-domain B decode does not pay in GEMMs: the `sel` decode is already
  4 instructions per register, and the GEMM is DPAS-bound.
  * In the s8 x s2 GEMM (ALU-bound int32 -> fp32 rescale) E4M3 costs 1-6%.
  * In int1 at M = 8 it costs 3-10% (load latency right before the decode, open).
* **Spills hide in tiles:** the old int2 x int8 default tile (32x64, WG 2x2) spilled 3.7 KB and turned a
  trivial convert into 0.5 ms. Always check the ISA spill size before a tile.

## MoE (E = 128, top-8, H = 2048, I = 768)

**Prefill at T = 1024 is memory-bound, and mostly by activations.** The unfused int2 layer moves about
454 MB and runs at the DRAM limit (5.88 ms against a 5.9 ms floor):
- weights are 160 MB (35%);
- the gathered rows, intermediates and the fp32 Y are the rest.

Controls on the up GEMM (25.8 GFLOP):

| | up GEMM |
| --- | --- |
| one dense GEMM of the same shape | 0.66 ms, 39 TFLOPS |
| real routing, all experts read one expert's weights (L3) | 1.08 ms |
| real MoE (128 experts from DRAM) | 1.39 ms |

The gap splits roughly half weight streaming, half DPAS wasted on partly empty 64-row tiles (about 64
rows per expert).

| T | [int2_moe_fused](../int2_moe_fused) | int2_moe (unfused) | bitcos_moe (fused BITCOS) | [bitcos_panel_moe](../bitcos_panel_moe) |
| --- | --- | --- | --- | --- |
| 1024 | **4.31 ms** | 5.87 ms | 6.31 ms | 7.63 ms |
| 2048 | **7.62 ms** | 9.90 ms | 11.44 ms | 12.06 ms |
| 4096 | **15.37 ms** | 18.25 ms | 22.19 ms | 21.24 ms |
| 8192 | **31.61 ms** | 34.99 ms | 43.51 ms | 39.08 ms |

What the fused blueprint gains at T = 1024:
- **Fused gate+up:** 2.31 vs 2.83 ms (one A read, no U round trip).
- **Down with the combine in its epilogue (fp32 atomics):** 1.51 vs 2.62 ms.
- **Gather inside the GEMM:** not adopted. It was 1.1-1.4 ms slower than a separate gather pass,
  because per-row loads cost more than 2D blocks.

Other MoE notes:
- BITCOS panel decode for MoE only pays from T = 4096: at T = 1024 each expert's weights are read
  about once anyway.
- BITCOS E4M3 MoE ([bitcos_fp8s_moe](../bitcos_fp8s_moe)): decode 125 us/layer (fp16 wls 117 us),
  prefill 5.45 ms at T = 1024.

## MoE with compact formats per projection (E = 288, top-8, H = 4096, I = 2048)

[fp8s_moe](../fp8s_moe): binary gate/up as native 1-bit masks (1.06 b/w), ternary projections as BITCOS (z = 0.375:
1.76 b/w), E4M3 scales, decode GEMVs and the fused prefill (gate+up in one GEMM, combine in down's epilogue).
Tuned tiles and the full table in its README. Effective TFLOPS = 2 T k 3 H I / time.

| T | int1 gate/up + BITCOS down | BITCOS gate/up + down |
| --- | --- | --- |
| 1 | 416 us, 98.6% roofline | 572 us, 97.1% |
| 8 | 3267 us, 91.6% | 4358 us, 92.2% |
| 512 | 17.5 ms, 11.8 TFLOPS, 84.3% roofline | 23.2 ms, 8.9 TFLOPS, 85.5% |
| 2048 | 33.1 ms, 24.9 TFLOPS, 44.6% | 49.5 ms, 16.7 TFLOPS, 40.0% |

- Decode stays at 92-99% of the roofline: native 1-bit gate/up makes the block 1.37x faster than all-BITCOS.
- Small batches give each expert about T k / E rows (14 at T = 512): 16-32-row tiles, not 64.
- At T = 2048 the BITCOS decode inside the GEMM is the limit (40-45% of the roofline).

## Open items

* Item 4 of the plan: the FP8-domain decode against the `sel` decode at GEMV and M = 8 (int2_fp8s_upcvt
  default GEMV vs `-DGEMV_SEL`).
* int1 E4M3 at M = 8: load the scale a step ahead, or an int1 x int8 DPAS path.
* MoE: E4M3 scales and BITCOS experts on the fused blueprint (done for 1-bit and BITCOS in fp8s_moe). Next:
  BITCOS prefill at large T (panel decode or s8 x s2), int1 x int8 DPAS for binary experts.
