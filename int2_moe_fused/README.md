# int2_moe_fused

MoE prefill blueprint on int2 experts (fp16 DPAS, the int2_fp16_upcvt tile loop) with the
**intermediate activation traffic folded away**. At T = 1024 (E = 128, top-8, H = 2048, I = 768) the
unfused layer moves about 454 MB, 65% of it activations and intermediates, and runs at the DRAM limit.

Per layer ([int2_moe_fused.cl](int2_moe_fused.cl)):

| kernel | what it removes |
| --- | --- |
| `int2_moe_route` | (unchanged routing: rows per expert, row-tile offsets, perm, inv) |
| `int2_moe_gather` | gathered rows Xs (kept: a separate pass beats per-row loads in the GEMM) |
| `moe_gate_up` | gate and up from **one** A load into one tile pair, `silu(gate) * up` in the epilogue: no second A read, no U round trip |
| `moe_down_combine` | `O32[token] += rw * (H . down)` by fp32 global atomics in the epilogue: no fp32 Y write/read, no combine pass |
| `moe_finalize` | O = DT(O32) and re-zeroes O32 for the next layer |

`--gather-in-gemm` (no `-DPREGATHER`) loads the A rows of `moe_gate_up` from X by token instead of a
gathered copy. That saves the 33.5 MB Xs, but per-row loads are slower than 2D block reads
(+1.1-1.4 ms at T = 1024 even with 64-K row loads, `-DRK=4`).

```bash
make CXX=g++ && cd build
./int2_moe_fused_ocl --t 1024 --check 8           # host reference on 8 tokens; tiles gate_up 32,16,2,2 / down 32,32,2,4
```

The driver rotates X, O and the expert weights over `--sets` layers and times route / gather /
gate_up / down_combine / finalize.

## Results (Panther Lake iGPU, layer time, 2026-12-03)

| T | fused | int2_moe prefill (unfused) | speed-up |
| --- | --- | --- | --- |
| 1024 | 4.31 ms, 17.9 TFLOPS | 5.87 ms, 13.2 TFLOPS | x1.36 |
| 2048 | 7.62 ms, 20.3 TFLOPS | 9.90 ms, 15.6 TFLOPS | x1.30 |
| 4096 | 15.37 ms, 20.1 TFLOPS | 18.25 ms, 16.9 TFLOPS | x1.19 |
| 8192 | 31.61 ms, 19.6 TFLOPS | 34.99 ms, 17.7 TFLOPS | x1.11 |

At T = 1024 the fused gate+up takes 2.31 ms against 1.41 + 1.42 ms for separate up and gate. Down with
the combine folded in takes 1.51 ms, against 1.73 + 0.89 ms.

Next steps: E4M3 scales and BITCOS experts on this blueprint (the panel-decode prototype is
[../bitcos_panel_moe](../bitcos_panel_moe)).
