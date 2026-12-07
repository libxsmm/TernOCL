# fp8s_moe

MoE experts with **E4M3 (FP8) scales** in compact formats for Xe3 (Panther Lake iGPU): binary gate/up as native
1-bit masks, ternary projections as BITCOS. Each projection keeps its own format; nothing is expanded to 2 bits.
One routed MoE block (gate, up, SiLU, down, routing-weighted sum over the top-k) per call, fp16 activations, fp32
accumulation.

| projection | format | bits/weight incl. scales | kernel file |
| --- | --- | --- | --- |
| gate/up, binary `{-1, +1}` | 1-bit select masks ([../int1_fp8s_upcvt](../int1_fp8s_upcvt) layout) | 1.0625 | [int1_fp8s_moe.cl](int1_fp8s_moe.cl) |
| gate/up, ternary | BITCOS, sign-interleaved ([../bitcos_fp8s_moe](../bitcos_fp8s_moe) layout) | 1 + (1 - z) + 0.0625, plus pad and slice ranks | [bitcos_fp8s_moe_fused.cl](bitcos_fp8s_moe_fused.cl) |
| down, ternary | BITCOS | same | [bitcos_fp8s_moe_fused.cl](bitcos_fp8s_moe_fused.cl) |

z is the zero fraction of the ternary weights (z = 0.375: 1.76 b/w measured). Scales use the step-pair layout of
[../common/e4m3.clh](../common/e4m3.clh), one per 128 weights. `-DSCALE_MUL` (default 1) applies a per-tensor power of
two to the fp32 result, so scales below the E4M3 normal range can be stored shifted up.

## Which path to use (Panther Lake, E = 288, top-8, H = 4096, I = 2048)

| layer type | T | path | flags |
| --- | --- | --- | --- |
| any | 1-8 (decode) | decode GEMVs | int1 gate/up: `--gu 2,8,1 --dn 2,1,2`; BITCOS gate/up: `--gu 2,4,1 --dn 1,1,1` |
| binary gate/up, ternary down | 512 | fused prefill (default) | `--tile-gu 32,16,1,4 --tile-dn 32,32,1,4` |
| binary gate/up, ternary down | >= 2048 | binary gate/up on s8 x s2 DPAS ([../int1_via_int2_x_int8_dpas](../int1_via_int2_x_int8_dpas)), i8wg down + combine | `--pf-kernel i8wg --down-y --gu-i8 --tile-gu 16,32,1,4 --tile-dn 16,64,4,2` |
| binary gate/up, any T | - | one weight copy for all of the above | add `--gu-pc` to every run (decode, fused and `--gu-i8`) |
| all-ternary | < 2048 | fused prefill (default) | `--gu-fmt bitcos --tile-gu 16,32,1,4 --tile-dn 16,32,1,4` |
| all-ternary | >= 2048 | BITCOS -> int2 shared per work-group, s8 x s2 DPAS, fp16 down rows + combine | `--gu-fmt bitcos --pf-kernel i8wg --down-y --tile-gu 16,32,4,2 --tile-dn 16,64,4,2` |

The all-ternary large-T path ([bitcos_i8_moe_wg.cl](bitcos_i8_moe_wg.cl)) quantizes activations to int8 per (row,
128-group). It is 1.2-1.3x faster than the fused kernel from T = 2048: 40.2 vs 49.8 ms at 2048, 69.2 vs 87.4 at 4096,
131.3 vs 168.3 at 8192. Its error against the fp64 reference is about 1.5e-2 (fp16 paths: 3e-4). The driver does
not switch paths by T; pass the flags above. Details and the variants that did not pay are under "Large-T BITCOS
prefill" below.

The binary large-T path (`--gu-i8`, [../int1_via_int2_x_int8_dpas/int1_i8_moe.cl](../int1_via_int2_x_int8_dpas/int1_i8_moe.cl))
runs the 1-bit gate/up on s8 x s2 DPAS with the same int8 activations (about 1.2e-2 error). Block: 27.6 vs 32.9 ms
at T = 2048, 47.5 vs 60.7 at 4096, 90.7 vs 119.1 at 8192 (gate_up alone 1.35-1.58x). At T = 512 it is at parity
(17.6 vs 17.5 ms); keep fused. See "Binary gate/up on s8 x s2 DPAS" below.

## Kernels

**Decode (T < 16)**: one row per (token, expert slot), one launch for all experts.

| kernel | does |
| --- | --- |
| `int1_fp8s_moe_gate_up` / `bitcos_fp8s_moe_gate_up` | `H[g] = silu(x . gate_e) * (x . up_e)`, gate and up share the activation loads |
| `bitcos_fp8s_moe_down` + `bitcos_fp8s_moe_reduce` | `Y[g] = rw[g] * (H[g] . down_e)`, then the top-k sum per token |
| `bitcos_fp8s_moe_down_sum` | the same in one launch (a work-group walks the top-k experts of a token) |

Tiles `nsg,ls,u`: sub-groups along N, sub-groups splitting K (reduced in SLM), k-steps of loads in flight (int1).

**Prefill (T >= 16)**: the fused blueprint of [../int2_moe_fused](../int2_moe_fused) on these formats.

| kernel | does |
| --- | --- |
| `moe_route`, `moe_gather` ([../common/moe_route.clh](../common/moe_route.clh)) | rows grouped by expert, row-tile table, expert-sorted activations |
| `int1_fp8s_moe_gate_up_fused` / `bitcos_fp8s_moe_gate_up_fused` | gate and up from one A tile, SiLU * up in the epilogue |
| `bitcos_fp8s_moe_down_combine` | down with the routing weight and the top-k sum in the epilogue (fp32 atomics): no Y buffer, no combine pass |
| `fp8s_moe_finalize` ([../common/moe_fp8s.clh](../common/moe_fp8s.clh)) | output cast, re-zeroes the fp32 accumulator for the next call |

Tiles `mt_m,mt_n,wg_m,wg_n`: sub-group tile and work-group shape. gate_up and down may differ but must share the
row tile `mt_m * wg_m`.

## Build, validate, run

```bash
make CXX=g++
./validate.sh                       # 12 configurations vs fp64 host reference, with negative controls
./bench.sh                          # tuned tiles below, T = 1, 2, 4, 8, 512, 2048, both gate/up formats
./sweep.sh decode 1 int1            # tile sweeps: decode|prefill, T, int1|bitcos [extra args]
cd build && ./fp8s_moe_ocl --t 512 --gu-fmt int1 --pin-cpu 4 --peak 79.5
```

Driver options: `--t --e --topk --h --i` (shape, default E = 288, top-8, H = 4096, I = 2048), `--z`, `--gu-fmt
int1|bitcos`, `--path auto|decode|prefill`, `--gu/--dn nsg,ls,u`, `--down-sum`, `--tile-gu/--tile-dn
mt_m,mt_n,wg_m,wg_n`, `--routes` (rotating routing sets, default 16), `--iters`, `--warm-ms`, `--check` (tokens checked
against the fp64 reference), `--no-neg`, `--peak` (GB/s for the % column), `--pin-cpu`.

Every run checks the output of routing set 0 against an fp64 host reference (relative error gate 1e-2) and runs a
negative control (the up scales on gate must fail the check) before timing. The process exits non-zero on failure.

## Tuned tiles (Panther Lake, E = 288, top-8, H = 4096, I = 2048, z = 0.375)

| case | gate/up int1 | gate/up BITCOS |
| --- | --- | --- |
| decode (T = 1..8) | `--gu 2,8,1 --dn 2,1,2` | `--gu 2,4,1 --dn 1,1,1` |
| prefill T = 512 | `--tile-gu 32,16,1,4 --tile-dn 32,32,1,4` | `--tile-gu 16,32,1,4 --tile-dn 16,32,1,4` |
| prefill T = 2048 | `--tile-gu 32,16,1,2 --tile-dn 32,32,1,4` | `--tile-gu 32,16,1,4 --tile-dn 32,32,1,4` |

At T = 512 an expert gets about 14 rows on average, so 16- and 32-row tiles beat 64 (64-row tiles are 2-5x slower).

## Results

`./bench.sh`: BKM of [../docs/ptl_xe3_results.md](../docs/ptl_xe3_results.md) (threads pinned to one core after
setup, 10 s between runs, 1 s warm-up over 16 rotating routing sets, device events, block = first kernel start to last
kernel end). Bytes are the weights of the distinct experts each call touches. Read roofline 79.5 GB/s. Effective
TFLOPS = 2 T k 3 H I / time.

| T | int1 gate/up + BITCOS down | % roofline | BITCOS gate/up + down | % roofline |
| --- | --- | --- | --- | --- |
| 1 | 416 us | 98.6% | 572 us | 97.1% |
| 2 | 833 us | 97.0% | 1127 us | 97.0% |
| 4 | 1635 us | 96.8% | 2217 us | 96.5% |
| 8 | 3267 us | 91.6% | 4358 us | 92.2% |

| T | int1 gate/up + BITCOS down | TFLOPS | % roofline | BITCOS gate/up + down | TFLOPS | % roofline |
| --- | --- | --- | --- | --- | --- | --- |
| 512 | 17.5 ms | 11.8 | 84.3% | 23.2 ms | 8.9 | 85.5% |
| 2048 | 33.1 ms | 24.9 | 44.6% | 49.5 ms | 16.7 | 40.0% |

* Decode runs at 92-99% of the read roofline, so time follows bytes: the int1 configuration is 1.37x faster than
  all-BITCOS because gate and up are 1.06 instead of about 1.75 bits per weight.
* Prefill at T = 512 is still weight-bandwidth-bound (84-86%). At T = 2048 the BITCOS decode in the GEMM inner loop
  dominates. For all-ternary experts at large T, the 2-bit or L3-panel paths
  ([../int2_moe_fused](../int2_moe_fused), [../bitcos_panel_moe](../bitcos_panel_moe)) are the alternative.

## Panel option (`--panel EG`, [bitcos_panel_i8_moe.cl](bitcos_panel_i8_moe.cl))

Prefill alternative for the BITCOS projections: per group of EG experts, `bitcos_moe_to_int2` decodes the BITCOS
weights into an int2 panel meant to stay in L3, then `bitcos_pmoe_gemm_i8` runs the native s8 x s2 DPAS on it with
activations quantized to int8 upfront (`quant_a`, `int2_moe_gather_q`, `int2_moe_combine` of
[../int2_moe](../int2_moe)). With `--gu-fmt int1` only down uses the panel. Checked against the fp64 reference with
a 5e-2 gate (int8 activations).

Measured against the fused kernels (EG = 4, the best group size: 8 MiB of int2), block time and effective TFLOPS:

| T | all BITCOS, fused | all BITCOS, panel | int1 + BITCOS down, fused | int1 + panel down |
| --- | --- | --- | --- | --- |
| 2048 | **50.1 ms**, 16.5 | 57.9 ms, 14.3 | **33.0 ms**, 25.0 | 41.4 ms, 19.9 |
| 4096 | **87.5 ms**, 18.8 | 90.2 ms, 18.3 | **60.7 ms**, 27.2 | 72.6 ms, 22.7 |
| 8192 | 168.1 ms, 19.6 | **155.6 ms**, 21.2 | **118.9 ms**, 27.7 | 133.9 ms, 24.6 |

The decode pass costs 7.6-16 ms per projection at any T: it reads the BITCOS weights and writes the int2 panel
at about DRAM speed. That outweighs the faster s8 x s2 GEMMs up to T = 4096. The panel only pays for all-ternary
experts at T >= 8192 (+8%). Groups of 1-2 experts launch too many small GEMMs, and 8 experts fall out of L3.

## Large-T BITCOS prefill (`--pf-kernel wg|i8wg`, `--rank-tab`, `--down-y`)

At T >= 2048 the fused BITCOS prefill is decode-bound: the same GEMM with the 1-bit decode runs gate+up at 37.9
TFLOPS, with the BITCOS decode at 17.5. Variants, all keeping BITCOS storage:

| option | kernel file | what changes |
| --- | --- | --- |
| `--pf-kernel wg` | [bitcos_fp8s_moe_wg.cl](bitcos_fp8s_moe_wg.cl) | each 64-K step decoded once per work-group into SLM (double-buffered), shared by the WG_M sub-groups; A loaded per K16 chunk (64-row tiles compile without spills) |
| `--rank-tab` (with `wg`) | same | per-step sign ranks read from a ushort table `[E][K/64, N]` instead of the running popcount |
| `--pf-kernel i8wg` | [bitcos_i8_moe_wg.cl](bitcos_i8_moe_wg.cl) | BITCOS decoded straight to int2 codes (byte LUT) into SLM, shared by the work-group, native s8 x s2 DPAS on int8 activations (quantized upfront) |
| `--down-y` (with `i8wg`) | same | down writes fp16 rows plus a top-k combine pass instead of fp32 atomics |

T = 2048, all-ternary, gate_up / down / block (fused: 32,16,1,4 / 32,32,1,4):

| variant | gate_up | down | block |
| --- | --- | --- | --- |
| fused | 31.2 ms | 15.1 ms | 49.8 ms, 16.5 TFLOPS |
| wg (best tile) | 39.6 | 21.9 | 65.0 |
| wg + rank table | 42.5 | 24.0 | 69.9 |
| wg, 64-row tiles | 121-151 | 27-131 | 151-286 |
| i8wg | 25.0 | 15.1 | 43.5 |
| **i8wg + down-y** (`--tile-gu 16,32,4,2 --tile-dn 16,64,4,2`) | **23.2** | **12.4 + 1.9 combine** | **40.2 ms, 20.5 TFLOPS** |

All-ternary, fused vs i8wg + down-y: T = 512 23.3 vs 27.6 ms (keep fused), 2048 49.8 vs 40.2, 4096 87.4 vs 69.2,
8192 168.3 vs 131.3 (25.1 TFLOPS). With the fp16 int1 gate/up the fused path stays best (33.0 vs 34.6 ms at
T = 2048); `--gu-i8` (below) replaces it from T = 2048.

* Sharing the fp16 decode costs more than it saves. Each shared unit is 2 KB of SLM per 16 columns and 64 K, and
  the per-step barrier keeps the sub-groups in lockstep. The int2 codes are 8x smaller, so sharing them pays.
* The rank table removes a two-popcount dependency chain that was never the bottleneck, and it adds a load.
* 64-row sub-group tiles spill in the fused kernel (22-81 spilled variables). Without spills (wg) they still issue
  2-5x the sends per DPAS.
* fp32 atomics limit the down + combine: 16384 x 4096 atomics at T = 2048. fp16 rows and a combine pass save 1-3 ms.
* The int8 paths quantize activations per (row, 128-group): 1.3-1.6e-2 relative error against 3e-4 for the fp16
  paths, checked with a 5e-2 gate.

## Binary gate/up on s8 x s2 DPAS (`--gu-i8`)

With `--gu-fmt int1 --pf-kernel i8wg`, `--gu-i8` replaces the fp16 int1 gate/up with `int1_i8_moe_gate_up` from
[../int1_via_int2_x_int8_dpas](../int1_via_int2_x_int8_dpas). The driver repacks the binary experts on the host
into that directory's 1-bit layout. The kernel expands them in registers to int2 codes and runs gate and up on
the native s8 x s2 DPAS from the int8 activations of `quant_a` + `int2_moe_gather_q`, prefetching the next step's
weights and A tile. `int1_i8_moe_tiles` gives gate/up its own row tiling, so `--tile-gu` and `--tile-dn` may use
different row tiles. `--cl-opts "-D..."` passes extra build options to all programs (e.g. `-DPF=0 -DPFA=0`).

**One weight copy for decode and prefill (`--gu-pc`).** Without it, `--gu-i8` reads its own layout and the decode
kernels read select masks, i.e. two copies of the binary gate/up. With `--gu-pc` all int1 kernels read one
per-column layout, word `(kp, n)` = rows `32 kp + 2i` at bit `i` and `32 kp + 2i + 1` at bit `16 + i`:
* the fp16 decode GEMVs and the fused prefill build with `-DSHL` (int1_fp8s_upcvt.cl's shift decode, `shl` + `bfn`
  per DPAS register);
* `--gu-i8` reads the same words. Its 3-op expansion then feeds the DPAS K positions in a fixed order within each
  32-row block, and `int1_i8_moe_gather_q_pc` copies the int8 activation rows in that order (two `shuffle2` per
  32 bytes, in place of `int2_moe_gather_q`).

| path (E = 288, top-8, H = 4096, I = 2048) | select masks / own int1_i2 copy | `--gu-pc` (one copy) |
| --- | --- | --- |
| decode T = 1 / 2 / 4 / 8, block | 416.8 / 832.2 / 1636.0 / 3249.2 us | 415.0 / 831.9 / 1643.5 / 3231.6 us |
| fused prefill T = 512, gate_up | 9.02 ms | 9.06 ms |
| `--gu-i8` T = 2048 / 4096 / 8192, gate_up | 10.76 / 16.88 / 31.91 ms | 10.73 / 16.89 / 31.82 ms |
| `--gu-i8` T = 2048 / 4096 / 8192, block | 27.57 / 47.57 / 90.72 ms | 27.56 / 47.57 / 90.69 ms |

| T | gate_up, fp16 int1 fused | gate_up, `--gu-i8` | block, fused | block, `--gu-i8` + i8wg down-y |
| --- | --- | --- | --- | --- |
| 512 | 9.02 ms | 8.69 ms | 17.5 ms | 17.6 ms (with `--tile-dn 16,32,1,4`) |
| 2048 | 14.54 ms | **10.78 ms** | 32.9 ms | **27.6 ms** |
| 4096 | 26.72 ms | **16.91 ms** | 60.7 ms | **47.5 ms** |
| 8192 | 50.09 ms | **31.81 ms** | 119.1 ms | **90.7 ms** |
