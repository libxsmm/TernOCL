# bitcos_panel_moe

Prototype: BITCOS MoE prefill as L3-resident int2 expert groups + fp16 DPAS, the
[../bitcos_panel_f16](../bitcos_panel_f16) scheme per group of `--eg` experts.
1. `bitcos_moe_to_int2` decodes the group's BITCOS experts into an int2 scratch, skipping experts
   without tokens.
2. `bitcos_pmoe_gemm_mt` runs int2_moe_gemm_mt over that group's row tiles.

Routing, gather and combine are those of int2_moe_prefill.cl.

```bash
make CXX=g++ && cd build && ./bitcos_panel_moe_ocl --t 1024 --eg 16 --check 4
```

Result: at T = 1024 it **loses** to the fused BITCOS MoE prefill: 7.63 ms against bitcos_moe 6.31 ms.
The decode pass (2.4 ms per layer, near DRAM speed) is pure extra traffic, because each expert's
weights are read about once at that T anyway. It wins only from T = 4096: 21.2 vs 22.2 ms at
T = 4096, 39.1 vs 43.5 ms at T = 8192. 32-expert groups (12.6 MB) are slower than 16. Kept as a
reference; the MoE prefill lever is activation traffic ([../int2_moe_fused](../int2_moe_fused)).
