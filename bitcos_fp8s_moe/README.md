# bitcos_fp8s_moe

BITCOS ternary MoE experts with **E4M3 scales**, built on the FP8-domain decode of
[../bitcos_fp8s_upcvt](../bitcos_fp8s_upcvt) (both kernel files include it). Same experts, routing and
host reference as [../bitcos_moe](../bitcos_moe); scales per expert in the step-pair layout
([../common/e4m3.clh](../common/e4m3.clh)).

| file | kernels |
| --- | --- |
| [bitcos_fp8s_moe.cl](bitcos_fp8s_moe.cl) (decode) | `bitcos_fp8s_moe_gate_up`, `_down`, `_reduce`, `_down_sum`: one launch covers every (token, expert) pair |
| [bitcos_fp8s_moe_prefill.cl](bitcos_fp8s_moe_prefill.cl) (prefill) | `bitcos_fp8s_moe_gemm_mt`: grouped M-tiled GEMM over expert row tiles (routing from `../common/moe_route.clh`) |

`-DSCALE_MUL=<float>` (default 1) multiplies the decode kernels' fp32 results by a per-tensor power of two. The
fused prefill on these buffers is in [../fp8s_moe](../fp8s_moe).

```bash
make CXX=g++ && cd build
./bitcos_fp8s_moe_ocl                                    # decode, host check
./bitcos_fp8s_moe_prefill_ocl --t 1024 --check 8 --y16   # prefill, host check
```

Results (Panther Lake iGPU, E = 128, top-8, H = 2048, I = 768, z = 0.40):
- **Decode:** 125.1 us per layer, about 7% slower than the fp16-scale bitcos_moe wls kernel
  (117.2 us).
- **Prefill, T = 1024:** 5.45 ms with `--y16`, against fp16 BITCOS 5.54, `bitcos_moe_i8 --int8 0` 5.15,
  int2 x int8 4.56.

MoE prefill at T = 1024 is dominated by activation traffic, not weights; see
[../int2_moe_fused](../int2_moe_fused) and [../docs/ptl_xe3_results.md](../docs/ptl_xe3_results.md).
