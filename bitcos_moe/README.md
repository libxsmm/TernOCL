# bitcos_moe

Qwen3-30B-A3B-style MoE experts (E = 128, top-8, H = 2048, I = 768) on BITCOS ternary weights
(presence bitmap + compacted signs, see [../bitcos_fp16_upcvt](../bitcos_fp16_upcvt)). The experts of one
projection are sign-interleaved BITCOS buffers back to back (`O[e]` = first word of expert e, 64 B
aligned); scales `[E, K/128, N]`; slice ranks `[E, LS-1, N]`.

| file | kernels |
| --- | --- |
| [bitcos_moe.cl](bitcos_moe.cl) | decode on the wls GEMV (fp16 DPAS): `bitcos_moe_gate_up` (silu(gate) * up), `bitcos_moe_down`, `bitcos_moe_reduce`, `bitcos_moe_down_sum` (down + reduce) |
| [bitcos_moe_i8.cl](bitcos_moe_i8.cl) | BITCOS decoded straight into int2 codes (byte table) on the s8 x s2 DPAS, activations int8 per 128-group: the same decode kernels with `_i8_`, and the prefill GEMM `bitcos_moe_gemm_mt_i8` |
| [bitcos_moe_prefill.cl](bitcos_moe_prefill.cl) | prefill on the fp16 M-tiled GEMM: `bitcos_moe_gemm_mt` per expert segment, routing in [../common/moe_route.clh](../common/moe_route.clh) |

```bash
make && cd build
./bitcos_moe_ocl --t 1 --z 0.40 --gu 2,1,1 --dn 2,3,1 --fused            # decode, wls
./bitcos_moe_ocl --t 1 --z 0.40 --int8 --gu 4,1,1 --dn 2,1,1             # decode, int2 codes + int8 DPAS
./bitcos_moe_prefill_ocl --t 1024 --z 0.40 --int8 0 --tile 32,32,1,4 --y16  # prefill
```

Decode tiles are `nsg,ls,pfd` (pfd <= 1: no bitmap prefetch). `--il-pad 2` restores the dense packer's 2
pad rows per sign tile (default 0: those rows only feed unconsumed bits, so the next tile's words do).
`--y16` writes the down output in fp16 (halves the combine traffic). Opt-in experiments: `-DGU2` (gate and
up in one k loop), `-DSWP` (software-pipelined bitmap/sign loads), `-DSLMB` (prefill: decode each column
block once per work-group into SLM). None of them was faster on the Arc 140V.

## Results (Arc 140V, measured read roofline 107 GB/s)

Final numbers: [tools/lnl/moe_final.sh](../tools/lnl/moe_final.sh), median of 5 (decode) / 3 (prefill)
alternating rounds over all variants, host on E-core 4, 15 s idle before each run, 1 s warm-up. GB/s counts
the bytes actually read (BITCOS buffers incl. interleave padding, scales).

Decode, T = 1, one layer (gate_up + down + reduce):

| variant | z | bits/weight | layer | GB/s | % roof | vs int2 |
| --- | --- | --- | --- | --- | --- | --- |
| int2 fp16 upcvt ([../int2_moe](../int2_moe)) | - | 2.13 | 106.6 us | 94.1 | 88% | 1.00 |
| int2 x int8 DPAS (`int2_moe_ocl --int8`) | - | 2.13 | 99.2 us | 101.1 | 94% | x1.075 |
| BITCOS wls | 0.30 | 1.91 | 98.0 us | 92.0 | 86% | x1.087 |
| BITCOS wls | 0.35 | 1.87 | 96.5 us | 91.2 | 85% | x1.105 |
| BITCOS wls | 0.40 | 1.82 | 95.7 us | 89.4 | 83% | x1.113 |
| BITCOS wls | 0.45 | 1.76 | 94.1 us | 88.4 | 82% | x1.133 |
| BITCOS wls | 0.50 | 1.71 | 93.5 us | 86.4 | 81% | x1.139 |
| BITCOS -> int2 + int8 DPAS | 0.30 / 0.40 / 0.50 | | 102.8 / 99.9 / 98.9 us | 86.5 / 84.4 / 80.4 | 81 / 79 / 75% | x1.04 / 1.07 / 1.08 |

The small expert GEMVs are not DRAM-bound for BITCOS: the % of roof drops as z rises (fewer bytes, same
decode work). Fewer bytes from pad-free interleaving, gate/up in one loop and software pipelining left the
time unchanged or slower.

Prefill, T = 1024 (skewed routing, all 128 experts touched), fp16 Y (`--y16`) everywhere:

| variant | z | tile | layer | TFLOPS | vs int2 |
| --- | --- | --- | --- | --- | --- |
| int2 fp16 upcvt | - | 32,32,1,4 | 5.54 ms | 13.9 | 1.00 |
| int2 x int8 DPAS, upfront quant | - | 8,128,4,2 | 4.03 ms | 19.2 | x1.37 |
| BITCOS fp16 | 0.30 / 0.40 / 0.50 | 32,32,1,4 | 7.25 / 7.21 / 7.19 ms | 10.7 | x0.77 |
| BITCOS -> int2 + int8 DPAS | 0.30 / 0.40 / 0.50 | 32,32,1,4 | 6.57 / 6.57 / 6.56 ms | 11.8 | x0.84 |

Prefill is decode-bound: each row tile re-decodes its expert's columns. Sharing the decode through SLM
(`-DSLMB`, best 7.26 ms) did not help.
