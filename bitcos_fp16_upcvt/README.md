# bitcos_fp16_upcvt

OpenCL port of the XeTLA BITCOS ternary weight-only GEMV with fp16/bf16
activations (`xetla/include/experimental/group/gemm/impl/bitcos_fp16_upcvt_xmx_xe.hpp`
as the vLLM plugin builds it: `BITCOS_FP16_LUT`, `BITCOS_SIGN_GATHER4/3`).
BITCOS (BITmap + COmpacted Signs, [arXiv:2609.16338](https://arxiv.org/abs/2609.16338))
stores a presence bit per weight and a sign bit per non-zero, so a zero density
`z` costs `2 - z` bits per weight.

    C[m,n] = DT( epi( sum_k A[m,k] * code(k,n) * S[k/128, n] ) ),  code in {-1, 0, +1}

| tensor | type | layout |
| --- | --- | --- |
| A | DT | `[M, K]` row-major |
| B | uint32 | one buffer, three planes: bitmap `[K/32][N]` (bit c of word `(kp, n)` = weight `kp*32+c` of column n is non-zero), offsets `[N]` (first sign word of column n), signs (one bit per non-zero, column-major in k, 1 = -1), plus pad words |
| SR | uint32 | slice ranks `[LS-1][N]`: non-zeros of column n above each local-K-slice boundary `s*K/LS` |
| S | DT | `[K/128, N]` |
| C | DT, or fp32 with `--out-f32` | `[M, N]` |

This is the layout of `xetla_vllm_plugin.pack_bitcos` (host port in
[../common/bitcos.hpp](../common/bitcos.hpp)). N must be a multiple of 16 and
K a multiple of `64 * LS`; the GEMV takes M = 1..8, the M-tiled GEMM any M.

## BKM: fastest GEMV (`wls`, M = 1)

The fastest kernel so far is the M = 1 fp16 GEMV on the sign-interleaved layout with the `wls` defines
below. Every define is opt-in; without them this is the paper's kernel.

```bash
source /swtools/intel/2026.0/oneapi-vars.sh --force
source /swtools/intel-gpu/latest/intel_gpu_vars.sh  # GPU runtime, on nodes without a system one
unset IGC_ShaderDumpEnable IGC_DumpToCustomDir      # never time with shader dumps on
make && cd build  # run from build/: OpenCL resolves the kernel's #include in the cwd first
W="-DLUT_HB -DU2 -DA2D -DNPS -DSLM32 -DLB0 -DSGP -DW16"
G="--sign-il --m 1 --n 32768 --k 16384 --z 0.40"
./bitcos_fp16_upcvt_ocl $G --wgn 64 --ls 1 --opts "$W" --iters 20 --no-validate                       # Arc Pro B70
taskset -c 4 ./bitcos_fp16_upcvt_ocl $G --wgn 32 --ls 1 --opts "$W -DLUT_T" --iters 20 --no-validate  # Arc 140V
./bitcos_fp16_upcvt_ocl $G --wgn 64 --ls 1 --opts "$W" --iters 2 --sets 2 --distinct-sets  # validate: 2/2 sets PASSED
```

| define | effect | constraint |
| --- | --- | --- |
| `--sign-il` | signs packed interleaved (`SIGN_IL`): the 16 lanes' sign words share a 64 B line | needed by `SGP` |
| `LUT_HB` | 4-byte table entries (the four fp16 high bytes), widened in registers | M = 1, fp16, post-scale |
| `U2` | 128 K rows per iteration | K % (128 * LS) == 0 |
| `A2D` | A by a 2D block read | 64 B-aligned A; < 1%, leave it out where that is not guaranteed |
| `NPS` | presence nibble extracted straight into the table byte offset | `LUT_HB` |
| `SLM32` | two lookups per SIMD32 SLM gather (inline vISA) | `NPS` |
| `LB0` | table at SLM address 0, so the address math folds | dropped when LS > 1 |
| `SGP` | sign words from one 64-bit base plus immediate offsets | `--sign-il` |
| `W16` | lookups widened straight into the DPAS operand by 16-bit shifts | `SLM32` |
| `LUT_T` | transposed table: distinct adjacent entries in one gather are slow on Xe2-LPG | Lunar Lake only, no gain on the B70 |
| `PFD=2` | bitmap prefetch two steps ahead | tuning knob; none of the winners below use it |

Measuring:

* **Burst** (the paper's method): `--iters 20` over >= 2 GiB of rotating weight sets (default
  `--weights-gib 2`), mean device-event time (`Avg dev time`). Alternate BITCOS with the int2 baseline
  ([../int2_fp16_upcvt](../int2_fp16_upcvt) at its own best tile) for 3 rounds and take medians.
* **Tiles:** tune per shape and z over `--wgn` 32-256 x `--ls` 1-16, and re-time the top 3 with `-DPFD=2`.
* **Lunar Lake:** pin the host to an E-core (`taskset -c 4`) and idle 10-15 s between runs. After ~10 s of
  load the package's PL1 lowers the GPU clock, and steady state is 20-40% slower than burst.
* **Steady state:** trace a long run (`--trace` writes `wall_s dev_ms` per iteration) and average after the
  clock settles (35 s on Lunar Lake). On the B70 (230 W card limit) the mean over `--iters 4000` is already
  at the power-limited clock. `--pace-ms` sleeps between iterations; `--nowait` enqueues them all first.

  ```bash
  taskset -c 4 ./bitcos_fp16_upcvt_ocl $G --wgn 32 --ls 1 --opts "$W -DLUT_T" --iters 50000 --no-validate --trace t.txt
  awk 'NR == 1 {t0 = $1} $1 - t0 >= 35 {s += $2; n++} END {print s / n " ms"}' t.txt
  ```

Reference, 32768 x 16384, M = 1, burst (B70 on an Arrow Lake host, Arc 140V host pinned to E-core 4):

| GPU | z | `wls` | tile (wgn:LS) | int2 | speed-up |
| --- | --- | --- | --- | --- | --- |
| Arc Pro B70 | 0.30 | 0.210 ms | 256:1 | 0.240 ms | x1.14 |
| Arc Pro B70 | 0.40 | 0.209 ms | 64:1 | 0.240 ms | x1.15 |
| Arc Pro B70 | 0.50 | 0.206 ms | 256:1 | 0.240 ms | x1.16 |
| Arc 140V | 0.30 | 1.181 ms | 32:1 | 1.356 ms | x1.15 |
| Arc 140V | 0.40 | 1.120 ms | 32:1 | 1.358 ms | x1.21 |
| Arc 140V | 0.50 | 1.084 ms | 32:1 | 1.355 ms | x1.25 |

The paper kernel takes about 0.23 ms (B70) and 1.26 ms (Arc 140V, `-DLUT_T`) here. In steady state the
lead shrinks: x1.04-1.06 on the Arc 140V at z = 0.40 (1.58-1.60 vs 1.65-1.68 ms); on the B70 (4000
iterations) x1.02 at z = 0.30 and x0.99 at z = 0.50.

**In OpenVINO:** branch `feature_integrate_2bit_ocl_kernels_bitcos_wls` of
[libxsmm/openvino_ternary_support](https://github.com/libxsmm/openvino_ternary_support/tree/feature_integrate_2bit_ocl_kernels_bitcos_wls)
pins this kernel as its TernOCL submodule. Run with `OV_TERNOCL_INT2_BITCOS=1
OV_TERNOCL_INT2_BITCOS_XOPTS="-DLUT_HB -DU2 -DNPS -DSLM32 -DLB0 -DSGP -DW16"`. The plugin adds `SIGN_IL`,
adds `LUT_T` on integrated GPUs and halves LS until K % (128 * LS) == 0; `A2D` stays out because OpenVINO
does not guarantee its alignment. Without the variable the plugin runs the paper kernel.

**Tried, not adopted** (opt-in, off by default): `PK` (two lookups per 16-bit op: 10% fewer instructions,
same time), `PM` / `PMS` (16-entry presence table with multiply-deposited signs: 21% / 4.7x slower),
`HB_BYTES=2|1` (2-9% slower), `SPTR` (fewer instructions, not faster), `LRP` (lane-private table copies:
2-140% slower). `PROBE_*` are bottleneck probes that compute wrong results.

## Kernel ([bitcos_fp16_upcvt.cl](bitcos_fp16_upcvt.cl))

Per lane (one output column) and 64-row K step, the same messages as XeTLA
(and Fig. 6 of the paper):

* **Bitmap:** one 2D block read gives the two 32-row bitmap words of 16 columns.
* **Sign window:** the column's rank (its cursor into the sign stream) advances
  by one `popcount` per 32-row block. A single `vload3` at word `rank/32`
  (`load.ugm.d32x3`) covers the windows of both blocks, because a block
  consumes at most 32 sign bits. The window is muxed and aligned with `bfn`
  and shifts.
* **Lookup:** each block is 8 four-row groups. The presence nibble and the
  next four sign bits index a 256-entry SLM table of four codes in VNNI order
  (`load.slm.d32x2`, a 4-bit `pdep`), and the window shifts by
  `popcount(nibble)`.
* **Scale apply:**
  * fp16 (default): XeTLA's two SIMD32 `hf` multiplies on the looked-up dwords,
    as inline vISA (`hmul2`).
  * `--simt-mul`: the same in plain OpenCL (`half4 * half`). IGC de- and
    re-interleaves the four codes around four SIMD16 multiplies: 369 instead of
    213 loop instructions, 15% slower.
  * `--int-apply` (always used for bf16, which has no 16-bit multiply): the
    table holds `0 / 0x7fff / 0xffff` and one AND with `scale | 0x8000` gives
    `0 / +s / -s`. The B tile is bit-identical to the multiply.
* **Compute:** two DPAS of k = 16 per block, fp32 accumulate.
* **Work split:** `SGM` rows per sub-group, `NSG_N` sub-groups along N
  (`--wgn = 16*NSG_N`), `LS` sub-groups splitting K. Slice `s` enters the sign
  stream at `SR[s-1]`, and the slices reduce through SLM.

### `bitcos_fp16_upcvt_gemm_mt` (prefill, any M)

* **Tile:** a sub-group computes an `MT_M x MT_N` tile (`--mt-m`, `--mt-n`);
  a work-group is `WG_M x WG_N` sub-groups (`--wg-m`, `--wg-n`). Selected with
  `--mt-m`.
* **Reuse:** per 64-k step and 16-column block, the two 32-row BITCOS blocks
  are unpacked once (bitmap read, sign gather, lookups, scale) and the four
  k16 B operands feed all `MT_M/8` DPAS row blocks. There is no K slicing, so
  slice ranks are not needed.
* **Memory:** A and C go through 2D block I/O (zero-filled reads, clipped
  writes), so ragged M works. 256 GRF.
* **Registers:** each step holds an `MT_M x 64` A tile, so `MT_M * MT_N >= 2048`
  (64x32, 128x16) spills.

Inner loop per 64 K rows on BMG (offline `ocloc` ISA):

| scale apply | instructions | `mov` | SIMD32 `hf` mul |
| --- | --- | --- | --- |
| XeTLA (plugin build) | 244 | 19 | 32 |
| OpenCL, inline-vISA `hmul2` (default) | 213 | 5 | 32 |
| OpenCL, `--int-apply` | 211 | 5 | 0 |
| OpenCL, `--simt-mul` | 369 | 132 | 0 |

## Driver ([main.cpp](main.cpp))

```bash
make CXX=g++
./build/bitcos_fp16_upcvt_ocl --m 1 --n 32768 --k 16384 --z 0.40 --wgn 256 --ls 1
```

Weights are random ternary at zero density `--z`, packed as `pack_bitcos`.
Methodology is the same as the int2 drivers: `--weights-gib` of rotating
distinct sets (default 2 GiB), device-event timing, and the `xetla_buff_cmp`
pass rule against an fp32 host gold. `--distinct-sets` validates every set
against its own gold. Epilogues: `--postop 0..4` and `--out-f32`, see the top
README. [validate.sh](validate.sh) covers every scale apply, bf16, LS 1-16,
z 0.1-0.95, M = 1..8 and the epilogues.

## Zero-density sweep ([zsweep.sh](zsweep.sh))

This is the paper's GEMV sweep (Fig. 13): N = 32768, K = 16384, M = 1, and z
from 0.05 to 0.95, with every point tuned independently.

* **XeTLA reference:** the paper's own harness,
  `bitcos_fp16_dpas_fp16scales_fast_test` (xetla branch `exp/bitcos-lut8-bitmask`,
  `make tuning`, production `-D` flags). Tiles: sg_n = 16, sg_k = 64 over
  wg_n x LS.
* **OpenCL:** wg_n x LS, the default fp16 apply.
* **Measurement:** per z, both winners are re-measured alternately, median of
  3, with >= 2 GiB of rotating weights.
* **int2 baselines:** the XeTLA and TernOCL int2 upcvt kernels at the same
  shape (2 bits/weight).

```bash
XB=/path/to/xetla/bitcos_fp16_dpas_fp16scales_fast_test/build bash zsweep.sh results/zsweep_b70.csv
PACE=15 XB=... bash zsweep.sh results/zsweep_lnl.csv                  # Lunar Lake
```

[shapes27b.sh](shapes27b.sh) runs the same per-shape procedure on the Bonsai 27B /
Bonsai 2 27B decode shapes at one z. Its int2 baselines use the vLLM plugin's
per-arch int2 config for each shape.

## Results (fp16 activations)

Speed-up is XeTLA BITCOS time / OpenCL BITCOS time.

**Bonsai 27B / Bonsai 2 27B decode GEMV shapes at z = 0.40** (M = 1, each
kernel tuned per shape, tile = wg_n:LS). Arc Pro B70:

| shape | K x N | XeTLA BITCOS | OpenCL BITCOS | speed-up | int2 XeTLA / TernOCL |
| --- | --- | --- | --- | --- | --- |
| mlp.gate_up_proj | 5120 x 34816 | 0.102 ms (32:8) | 0.102 ms (32:8) | x1.00 | 0.110 / 0.108 ms |
| mlp.down_proj | 17408 x 5120 | 0.057 ms (32:4) | 0.052 ms (32:4) | x1.09 | 0.054 / 0.059 ms |
| linear_attn.in_proj_qkvz | 5120 x 16384 | 0.051 ms (32:8) | 0.049 ms (32:4) | x1.05 | 0.048 / 0.046 ms |
| linear_attn.out_proj | 6144 x 5120 | 0.022 ms (32:4) | 0.021 ms (32:4) | x1.05 | 0.022 / 0.020 ms |
| self_attn.qkv_proj | 5120 x 14336 | 0.047 ms (64:2) | 0.044 ms (64:2) | x1.07 | 0.042 / 0.041 ms |
| lm_head | 5120 x 248320 | 0.655 ms (128:4) | 0.609 ms (32:4) | x1.08 | 0.722 / 0.697 ms |

Arc 140V (Lunar Lake, `PACE=15`):

| shape | K x N | XeTLA BITCOS | OpenCL BITCOS | speed-up | int2 XeTLA / TernOCL |
| --- | --- | --- | --- | --- | --- |
| mlp.gate_up_proj | 5120 x 34816 | 0.559 ms (64:4) | 0.538 ms (32:4) | x1.04 | 0.737 / 0.551 ms |
| mlp.down_proj | 17408 x 5120 | 0.319 ms (128:1) | 0.254 ms (128:1) | x1.25 | 0.347 / 0.303 ms |
| linear_attn.in_proj_qkvz | 5120 x 16384 | 0.313 ms (128:4) | 0.264 ms (256:1) | x1.19 | 0.321 / 0.252 ms |
| linear_attn.out_proj | 6144 x 5120 | 0.115 ms (128:1) | 0.103 ms (128:1) | x1.12 | 0.121 / 0.106 ms |
| self_attn.qkv_proj | 5120 x 14336 | 0.276 ms (128:4) | 0.239 ms (32:8) | x1.15 | 0.286 / 0.236 ms |
| lm_head | 5120 x 248320 | 3.516 ms (128:2) | 3.517 ms (32:4) | x1.00 | 4.041 / 3.786 ms |

On Lunar Lake at the paper's larger 32768 x 16384 shape, XeTLA gains from local
K slicing (LS = 4) while this kernel does not, which is not understood yet; that
sweep is not reported here.

**Prefill, M = 1024, z = 0.40** (Arc Pro B70, best of six tiles): 4.96 ms
(73.7 TFLOPS) on gate_up 5120 x 34816, 2.56 ms (71.2) on down 17408 x 5120,
1.95 ms (77.0) on qkv 5120 x 14336. This is 1.26-1.29x slower than the
TernOCL int2 prefill kernel (3.93 / 1.98 / 1.54 ms). XeTLA's BITCOS prefill
tiles have not been compared yet.

**Paper GEMV sweep** (Arc Pro B70, 32768 x 16384; the `--int-apply` scale path, whose B
tile is bit-identical to the default and which is 1-3% slower here):

| z | XeTLA BITCOS | OpenCL BITCOS | speed-up |
| --- | --- | --- | --- |
| 0.05 | 0.278 ms | 0.266 ms | x1.04 |
| 0.10 | 0.294 ms | 0.273 ms | x1.08 |
| 0.20 | 0.296 ms | 0.272 ms | x1.09 |
| 0.30 | 0.290 ms | 0.270 ms | x1.07 |
| 0.40 | 0.278 ms | 0.267 ms | x1.04 |
| 0.50 | 0.270 ms | 0.265 ms | x1.02 |
| 0.60 | 0.265 ms | 0.263 ms | x1.01 |
| 0.70 | 0.257 ms | 0.263 ms | x0.98 |
| 0.80 | 0.248 ms | 0.250 ms | x0.99 |
| 0.90 | 0.231 ms | 0.230 ms | x1.01 |
| 0.95 | 0.216 ms | 0.210 ms | x1.03 |

int2 at the same shape: XeTLA 0.294 ms, TernOCL 0.287 ms. With the default
(inline-vISA) apply, the first sweep points are x1.06 (z = 0.05), x1.08
(z = 0.10) and x1.10 (z = 0.15).
