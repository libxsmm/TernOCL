# bitcos_via_int2_x_int8_dpas

BITCOS ternary GEMM on the native **s8 x s2 DPAS** with activations quantized to int8 **upfront**
(per row and 128-group, `quant_a` of [../int2_via_int2_x_int8_dpas](../int2_via_int2_x_int8_dpas)).
Per 128-K step and 16-column block, the BITCOS weights are decoded once into int2 codes by a 256-entry
byte table. That is a pdep of the presence nibble and four sign bits into 2-bit fields, 8 lookups per
32-row block ([../common/bitcos_decode8.clh](../common/bitcos_decode8.clh)). The k32 DPAS takes the
codes natively.

`bitcos_i8_gemm_mt`: a sub-group owns an `MT_M x MT_N` tile. The decoded words are reused by all
MT_M/8 row blocks, each int8 A block by all MT_N/16 column blocks. Int32 partials per 128-group are
rescaled in fp32. The rescale is software-pipelined over row blocks with double-buffered int32
partials and precomputed `SB * 1/SA` factors, so DPAS chains do not serialize behind it.
`-DPIPE_FLAT` pipelines over the flattened (row, column) order; `-DSLMB` shares the decode of a
work-group through SLM.

```bash
make CXX=g++
./build/bitcos_i8_dpas_ocl --m 1024 --k 17408 --n 5120 --mt-m 48 --mt-n 32     # best tile here (WG 1x4)
```

Results (M = 1024, 17408x5120, z = 0.40, GEMM + 0.64 ms quantization): 48x32 5.65 + 0.64 = 6.29 ms (best;
32x32 6.79, 64x32 6.11, 80x32 spills). Decode cost per DPAS is about 1/(4 MT_M), so wide-N tiles only
amortize the A loads; the optimum balances M and N inside 256 GRF. This prototype is slower than the
L3 panel path ([../bitcos_panel_f16](../bitcos_panel_f16), 4.81 ms), which decodes each weight once
per panel instead of once per row tile.
