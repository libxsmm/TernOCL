# int1_via_int2_x_int8_dpas

Binary (1-bit, `{-1, +1}`) weights on the **native s8 x s2 DPAS** (`intel_sub_group_i8_i2_matrix_mad_k32`) with
int8 activations, E4M3 (FP8) scales. It is the binary counterpart of
[../int2_via_int2_x_int8_dpas](../int2_via_int2_x_int8_dpas): the same operation, activation quantization, int32
accumulation and per-128-group fp32 rescale. Only the weight format differs: 1 bit per weight in memory, expanded
in registers to the int2 DPAS operand.

    C[m,n] = DT( sum_g float(sum_{k in g} q[m,k] * b[k,n]) * (S[g,n] / SA[g,m]) ),  q = int8(A * SA), b in {+1, -1}

Weights take 1 bit plus 8/128 bits of scale, 1.0625 bits per weight (E4M3 step-pair scales,
[../common/e4m3.clh](../common/e4m3.clh)).

## Weight layout ([int1_i2.clh](int1_i2.clh))

`uint32 [K/32, N]`. Word `(kp, n)` holds rows `32 kp .. 32 kp + 31` of column `n`: bit `2j + 1` is row `32 kp + j`
and bit `2j` is row `32 kp + 16 + j` (j < 16). Bit 1 means -1, bit 0 means +1.

The DPAS B operand of a K32 chunk is two XeTLA int2 words (row `16c + j` at bits `2j`, `+1 -> 01`, `-1 -> 11`).
Thanks to the interleaving, the sign bits already sit at the odd positions (or one shift away), so the expansion
is two `or` and one `shl` per K32 chunk:

    rows  0..15:  m       | 0x55555555
    rows 16..31: (m << 1) | 0x55555555

A 128-K step of a 16-column block is a single `32b_4r16x1c` 2D read. This layout is not the select-mask layout of
[../int1_fp8s_upcvt](../int1_fp8s_upcvt). The fp8s_moe driver repacks its experts on the host for `--gu-i8`.

## Kernels

| file | kernel | does |
| --- | --- | --- |
| [int1_int8_dpas.cl](int1_int8_dpas.cl) | `int1_int8_gemv` | small M; knobs `SGM`, `NSG_N`, `LS`, `U` as `int2_int8_gemv` |
| | `int1_int8_gemm_mt` | prefill GEMM; tile `MT_M`, `MT_N`, `WG_M`, `WG_N`, plus prefetch of the next step's weights (`PF`, default 1) and int8 A tile (`PFA`, default 1) |
| | `quant_a` | from int2_int8_dpas.cl: per (row, 128-group) scale, int8 A with `-DWRITE_Q` (`--qmode 0`) |
| [int1_i8_moe.cl](int1_i8_moe.cl) | `int1_i8_moe_gate_up` | MoE prefill gate+up per expert row tile: gate and up from one int8 A tile, SiLU * up epilogue, `PF` / `PFA` prefetch |
| | `int1_i8_moe_tiles` | gate/up's own row tiling from `int2_moe_route`'s meta, so gate/up and down can use different row tiles |
| | `int1_i8_moe_gather_q_pc` | `int2_moe_gather_q` for weights in the per-column layout of the fp16 decode kernels (`int1_fp8s_upcvt.cl -DSHL`): copies the int8 rows in the K order that the expansion of those words feeds the DPAS, so decode and prefill share one weight copy (`fp8s_moe --gu-pc`) |

The MoE kernel runs from [../fp8s_moe](../fp8s_moe) (`--gu-fmt int1 --pf-kernel i8wg --gu-i8`), next to the
BITCOS i8wg down kernel.

## Build, validate, run

```bash
make CXX=g++
bash validate.sh                       # 43 cases: GEMV/GEMM, both qmodes, ragged shapes, DT scales, bf16, epilogue, negative controls
./build/int1_int8_dpas_ocl --m 1024 --k 17408 --n 5120 --qmode 0 --mt-m 16 --mt-n 32 --wg-m 4 --wg-n 4 --sets 12
PACE=8 bash bench.sh                   # the tables below, against int1_fp8s_upcvt
```

The driver is a copy of the int2 x int8 driver: same inputs, host gold, cache-defeat rotation, timing and pass
rule. B codes are `{1, 3}` for the gold and packed to the layout above for the device. E4M3 scales are the
default; `--sb-dt` selects DT scales. `--qmode 0` quantizes A upfront (int8 A + scales), `--qmode 1` quantizes in
the kernel.

## Tuned flags (Panther Lake iGPU, E4M3 scales, `--qmode 0`)

| M | flags |
| --- | --- |
| 1 | defaults (but [../int1_fp8s_upcvt](../int1_fp8s_upcvt) is at parity and needs no quantization pass) |
| 8 | `--nsg 2 --ls 8` (K = 5120), `--nsg 4 --ls 4` (K = 6144, 17408) |
| 1024 | `--mt-m 16 --mt-n 32 --wg-m 4 --wg-n 4`; N = 34816: `--mt-m 32 --mt-n 32 --wg-m 4 --wg-n 4` |

## Results (Panther Lake iGPU, pinned BKM via [../tools/ptl/bench.sh](../tools/ptl/bench.sh))

Shapes (K x N): gate_up 5120x34816, down 17408x5120, in_proj 5120x16384, out_proj 6144x5120. Times include the
activation quantization pass. The baseline is [../int1_fp8s_upcvt](../int1_fp8s_upcvt) (1-bit `sel` decode,
fp16 DPAS) with the same E4M3 scales.

| shape | M = 1, fp16 DPAS / s8 x s2 (% roofline) | M = 8, fp16 DPAS / s8 x s2 (% roofline) | M = 1024, fp16 DPAS / s8 x s2 (TFLOPS) |
| --- | --- | --- | --- |
| gate_up | 0.297 / 0.303 ms (101 / 98%) | 0.670 / 0.320 ms (46 / 96%) | 8.04 / 5.97 ms (45.4 / 61.2) |
| down | 0.162 / 0.157 ms (92 / 95%) | 0.595 / 0.185 ms (26 / 83%) | 4.34 / 3.08 ms (42.1 / 59.2) |
| in_proj | 0.148 / 0.156 ms (95 / 90%) | 0.390 / 0.158 ms (37 / 91%) | 3.76 / 2.45 ms (45.8 / 70.3) |
| out_proj | 0.057 / 0.059 ms (93 / 90%) | 0.211 / 0.069 ms (26 / 80%) | 1.38 / 1.03 ms (46.7 / 62.3) |

* **M = 8: 2.1-3.2x faster**, 80-96% of the read roofline instead of 26-46%. The fp16 DPAS kernel is
  decode-latency-bound at small M; s8 x s2 takes the weights almost as stored.
* **M = 1024: 1.34-1.53x faster**, 59-70 TFLOPS, above the 49 TFLOPS fp16 DPAS peak.
* **M = 1:** parity (both paths at the DRAM limit).
* The weight prefetch one step ahead is worth 11-12% in the GEMM (32x32 tile, `-DPF=0`: 48.4 vs 54.3 TFLOPS
  on down, 57.8 vs 64.8 on in_proj).
* Accuracy is that of int8 activations per (row, 128-group): within the int2 x int8 pass rule against the
  int8 host gold, and about 1.2e-2 relative error against an fp64 reference in the MoE block (fp16 activations:
  3e-4).

### MoE prefill gate/up (fp8s_moe driver, E = 288, top-8, H = 4096, I = 2048)

Binary gate/up, BITCOS down (z = 0.375). New: `--gu-fmt int1 --pf-kernel i8wg --down-y --gu-i8 --tile-gu 16,32,1,4
--tile-dn 16,64,4,2`. Baseline: the fused fp16 int1 prefill with its tuned tiles. Times are pinned medians over
rotating routes, each checked against the fp64 reference with a negative control.

| T | gate_up, fp16 int1 fused | gate_up, s8 x s2 | block, fused | block, s8 x s2 gate/up + i8wg down |
| --- | --- | --- | --- | --- |
| 2048 | 14.54 ms | **10.78 ms** (x1.35) | 32.9 ms | **27.6 ms** |
| 4096 | 26.72 ms | **16.91 ms** (x1.58) | 60.7 ms | **47.5 ms** |
| 8192 | 50.09 ms | **31.81 ms** (x1.58) | 119.1 ms | **90.7 ms** |

What mattered:
* Prefetching the next step's weights and A tile took gate_up from 13.7 to 10.8 ms at T = 2048. Without it the
  256-GRF kernel waits on its loads.
* Gate/up runs best with 16- or 32-row work-group tiles and down with 64-row tiles. `int1_i8_moe_tiles` builds
  gate/up's own tile table, which lets down keep its tile.
* The K loop is ALU-heavy: per 128-K step and 8x16 output block, one int32 -> fp32 convert, one multiply and one
  `mad` for the rescale, plus the expansion. Removing both (timing-only builds, before the prefetch) took gate_up
  from 13.7 to 10.8 ms only; the rest was load latency, which the prefetch hides.
