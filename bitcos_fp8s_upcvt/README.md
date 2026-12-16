# bitcos_fp8s_upcvt

BITCOS ternary GEMV / GEMM with **E4M3 (FP8) scales** for Xe3 (Panther Lake), fp16 activations and
DPAS, on the unchanged BITCOS buffer of [../bitcos_fp16_upcvt](../bitcos_fp16_upcvt) (presence bitmap
+ compacted signs, about 1.6 bits/weight at z = 0.40). Scales: step pairs `[ceil(K/256), N, 2]`
([../common/e4m3.clh](../common/e4m3.clh)).

**Decode in the FP8 domain** ([bitcos_fp8s_upcvt.cl](bitcos_fp8s_upcvt.cl)):
- a 256-entry SLM table maps (presence nibble, next four compact sign bits) to four FP8 masks
  (`0x00` absent, `0x7f` +1, `0xff` -1), half the SLM bytes of the fp16-code table;
- per DPAS register one SIMD16 `:uw` `and` both packs the row pair out of the 4-byte entry and applies
  the scale (`(s | 0x80) & mask` = 0 / +s / -s, four FP8 weights per 32-bit channel);
- the native `hf8 -> hf` convert (vISA `fcvt` from `:b`) gives the scaled fp16 operand.

The decode is 1.38-1.41x faster than the fp16 LUT + `hmul` path in isolation. That gain shows in the
fused prefill GEMM (+3-5% over fp16 BITCOS). The GEMV is DRAM-bound, so there FP8 only saves scale
bytes.

For single-row BITCOS GEMV, `--fp8-a` uses prepacked E4M3 activations with
the original or `--sign-il` weight layout. The driver packs activations
before timing and checks against the rounded inputs. The kernel decodes
two bitmap words together, accumulates two native HF8 DPAS operations in
FP32 and applies the E4M3 scale once per group. This requires native HF8
DPAS and the default byte-mask lookup table. Omit `--fp8-a` for FP16 input.

```bash
./build/bitcos_fp8s_upcvt_ocl --m 1 --k 5120 --n 34816 --fp8-a --sign-il \
  --nsg 1 --ls 5 --sets 2 --distinct-sets --iters 3 --warm-ms 0
```

Kernels: `bitcos_fp8s_upcvt_gemv` (GEMV / small M; `--sgm --wgn --ls`, `--sign-il`) and
`bitcos_fp8s_upcvt_gemm_mt` (fused GEMM; `--mt-m --mt-n --wg-m --wg-n`). For prefill the fastest
BITCOS path is [../bitcos_panel_f16](../bitcos_panel_f16) (`--fp8s`), 1.5-1.7x faster than this fused
GEMM.

```bash
make CXX=g++
./build/bitcos_fp8s_upcvt_ocl --sign-il --m 1 --k 17408 --n 5120 --wgn 32 --ls 2      # GEMV, validated
bash validate.sh .                                                                    # 23 cases
../tools/ptl/bench.sh bitcos_fp8s_upcvt 1 17408 5120 --sign-il --wgn 32 --ls 2 --iters 200
```

**BKM GEMV tiles on the Panther Lake iGPU** (`--wgn : --ls`): gate_up 5120x34816 64:1, down 17408x5120
32:2, in_proj 5120x16384 32:4, out_proj 6144x5120 32:2 (the same for the fp16 `wls` GEMV).

## Results (2026-12-04, details in [../docs/ptl_xe3_results.md](../docs/ptl_xe3_results.md))

| | fp16 scales (`wls` GEMV / fused GEMM) | E4M3 scales |
| --- | --- | --- |
| GEMV M = 1 (% of read roofline) | 93-99% | 94-98%, 1-5% faster |
| M = 8 (gate_up, down) | 72-85% | 71-81% |
| fused GEMM M = 1024 | 22.5-26.4 TFLOPS | 23.1-27.8 TFLOPS |
