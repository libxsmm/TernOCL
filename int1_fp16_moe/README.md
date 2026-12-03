# int1_fp16_moe

MoE experts (E = 128, top-8, H = 2048, I = 768) on 1-bit weights, the kernels of
[../int1_fp16_upcvt](../int1_fp16_upcvt) (predicated-select decode into the fp16 DPAS operand) in the
launch structure of [../int2_moe](../int2_moe): weights `[E, K/32, N]` select masks, scales `[E, K/128, N]`
(1.125 bits/weight).

| file | kernels |
| --- | --- |
| [int1_moe.cl](int1_moe.cl) | decode: `int1_moe_gate_up` (silu(gate) * up), `int1_moe_down`, `int1_moe_reduce`, `int1_moe_down_sum` |
| [int1_moe_prefill.cl](int1_moe_prefill.cl) | prefill: `int1_moe_gemm_mt` per expert segment, routing in [../common/moe_route.clh](../common/moe_route.clh) |

```bash
make && cd build
./int1_moe_ocl --t 1 --gu 1,1,2 --dn 2,3,1 --fused
./int1_moe_prefill_ocl --t 1024 --tile 32,32,1,4 --y16
```

## Results (Arc 140V, measured read roofline 107 GB/s, [tools/lnl/moe_final.sh](../tools/lnl/moe_final.sh))

| case | int1 | GB/s | % roof | int2 fp16 upcvt | speed-up |
| --- | --- | --- | --- | --- | --- |
| decode T = 1, layer | 59.2 us | 89.7 | 84% | 106.6 us | x1.80 |
| prefill T = 1024, layer (`--y16`) | 4.27 ms (18.1 TFLOPS) | | | 5.54 ms | x1.30 |
