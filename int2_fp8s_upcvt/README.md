# int2_fp8s_upcvt

int2 weight GEMV and large-M GEMM with **E4M3 (FP8) scales** for Xe3 (Panther Lake), fp16
activations and fp16 DPAS. It is a standalone variant of
[../int2_fp16_upcvt](../int2_fp16_upcvt) (same work split and tile knobs),
kept separate so that the XeTLA-compatible kernel stays unchanged.

    C[m,n] = fp16( epi( sum_k A[m,k] * code(k,n) * S[k/128, n] ) )

| tensor | type | layout |
| --- | --- | --- |
| A | fp16 | `[M, K]` row-major |
| B | ushort | `[K/8, N]`, sign / nonzero bit planes (see [Weight layout](#weight-layout)) |
| S | E4M3 | step pairs `[ceil(K/256), N, 2]` ([../common/e4m3.clh](../common/e4m3.clh)) |
| C | fp16, or fp32 with `--out-f32` | `[M, N]` |

Codes are `{0, +1, -1}`. N must be a multiple of 16 and at least 32 (the 2D
block read of B needs a 64 B row), K a multiple of 128; any M works.

**Scale layout.** The scales of two consecutive 128-K steps of a column are adjacent
(byte `(k/256 * N + n) * 2 + k/128 % 2`), so one 16-bit read per column, the same message
as fp16 scales, serves two steps. A 1-byte sub-group read per step made the compute-bound
GEMM 1.6x slower (7.25 vs 4.51 ms at M = 1024, 17408 x 5120); with the pair layout it is at
parity. All E4M3-scale kernels of the repo share this layout.

## Kernels

| kernel | M | B register build | default |
| --- | --- | --- | --- |
| `int2_fp8s_upcvt_gemv` | 1-8 | FP8-domain decode (`dq_fp8`, below) | `-DGEMV_SEL`: scale upconverted to fp16, predicated `sel` decode |
| `int2_fp8s_upcvt_gemm_mt` | large | scale upconverted to fp16 once per column and step, `sel` decode (`dq_sel`) | `-DGEMM_F8DQ`: FP8-domain decode |

The GEMM tile loop is int2_fp16_upcvt_gemm_mt's (`--mt-m --mt-n --wg-m --wg-n`, best
32 x 32 in 4 x 4 here). `dq_sel` is int2_fp16_upcvt's `dq_word` (two `and.nz` flags, two
`sel` per register) with the bit masks of the repacked planes.

## Dequantization ([int2_fp8s_upcvt.cl](int2_fp8s_upcvt.cl))

Each DPAS B register (16 columns x 2 rows, 32 fp16 channels) is built in the
FP8 domain and converted to fp16 at the end:

    w (per uw)  = sign bits at 7 / 15, nonzero bits at 0 / 8  (after one rol)
    sign        = w & 0x8080
    zmask       = (w & 0x0101) * 0xff                          // 0x00 or 0xff per byte
    fp8 pair    = (S ^ sign) & zmask                            // bfn.0x60, S = (s | s << 8)
    fp16        = fcvt fp8 -> hf                                // native, float pipe

* **Two registers per instruction:** a 16-bit channel holds the FP8 weights of
  rows `2c` and `2c+1` of one column, so each SIMD32 `:uw` op builds 64 FP8
  weights (two DPAS registers: `c` and `c + 4`). Byte-typed ALU ops would not
  help: Xe3 needs a stride-2 byte destination for them (only `mov` packs bytes).
* **Native E4M3 convert:** inline vISA `fcvt` from a `:b` source emits
  `mov (32) :hf <- :hf8` (`:ub` would be E5M2). Its source must start at GRF
  offset 0, so the high 32 bytes of each pair take one int-pipe byte copy first.
* **Per pair of registers:** `rol` (none for the first pair), 2 `and`, `mul`,
  `bfn`, byte copy, 2 `fcvt`. Against the 4-instruction predicated `sel` of
  int2_fp16_upcvt this is 1.37x faster in isolation (bit-exact, dequant-only
  microbenchmark on the Panther Lake iGPU, device 0xb08f, 80 EUs).
* **Scale:** one byte per (128-group, column) from the step-pair layout,
  replicated into both bytes of the 16-bit channel.

## Weight layout

The kernel takes B as `ushort [K/8, N]`: k16 block `kp` of column `n` is two
ushorts, `B[2 kp][n]` (half 0, DPAS registers 0..3) and `B[2 kp + 1][n]`
(half 1, registers 4..7). One `16b_2r16x1c` 2D block read loads a k16 block for
16 columns; the first 16 ushorts feed registers 0..3, the next 16 registers 4..7.

Register `c = 4h + cc` (rows `2c`, `2c+1` of the k16 block) is stored in half
`h`, pre-rotated by `2cc` so that one `rol` by `2cc` aligns it:

| bit of half `h` | content |
| --- | --- |
| `7 - 2cc` | sign of row `2c` |
| `15 - 2cc` | sign of row `2c + 1` |
| `(16 - 2cc) % 16` | nonzero of row `2c` |
| `8 - 2cc` | nonzero of row `2c + 1` |

Sign = bit 1 of the 2-bit code, nonzero = bit 0 (`{0, 1, 3}` = `{0, +1, -1}`).
The 16 bits of a half are all used and the size is the same as the XeTLA layout
(2 bits per weight). `repack_b()` in [main.cpp](main.cpp) converts from the
XeTLA layout (`uint32 [K/16, N]`, code of row `16 kp + r` at bits `2r`); models
need the same offline repack and E4M3 scales.

## Driver ([main.cpp](main.cpp))

```bash
make CXX=g++
./build/int2_fp8s_upcvt_ocl --m 1 --k 17408 --n 5120              # GEMV, validated
./build/int2_fp8s_upcvt_ocl --m 1 --k 5120 --n 34816 --postop 1   # fused SwiGLU gate
./build/int2_fp8s_upcvt_ocl --m 1024 --k 17408 --n 5120 --mt-m 32 --mt-n 32 --wg-m 4 --wg-n 4 --sets 12   # GEMM
bash validate.sh .                                                # tiles, ragged M, epilogues
PACE=12 bash bench.sh results.txt                                  # vs int2_fp16_upcvt, same tiles
```

Same methodology as int2_fp16_upcvt: >= 2 GiB of rotating weights, device-event
timing, fp32 host gold per 128-group (E4M3 scales decoded exactly), pass rule of
`xetla_buff_cmp` (ulp 64 / abs 8, rel 1e-3). Flags: `--m --n --k --iters
--no-validate --distinct-sets --sets --weights-gib --sgm --wgn|--nsg --ls --u
--postop 0..4 --out-f32 --mt-m --mt-n --wg-m --wg-n --warm-ms --cl --opts --build-log`.
Default GEMV tiles are the int2_fp16_upcvt M = 1 table, so both kernels compare at equal tiles.

## Results (Panther Lake iGPU 0xb08f, Core Ultra 5 338H, 2x DDR5-5600, fp16, M = 1)

[bench.sh](bench.sh): both kernels at the same tile, alternated 3x with 12 s idle
before each run, host pinned to E-core 4, median. Measured read roofline: 77 GB/s.

| shape | K x N | fp16 scales (ms) | E4M3 scales (ms) | speed-up |
| --- | --- | --- | --- | --- |
| 8B qkv | 4096 x 6144 | 0.0904 | 0.0892 | x1.013 |
| 8B o_proj | 4096 x 4096 | 0.0597 | 0.0590 | x1.011 |
| 8B gate_up | 4096 x 24576 | 0.3373 | 0.3343 | x1.009 |
| 8B down | 12288 x 4096 | 0.1737 | 0.1701 | x1.021 |
| 8B lm_head | 4096 x 151680 | 2.059 | 2.004 | x1.027 |
| 27B gate_up | 5120 x 34816 | 0.5888 | 0.5744 | x1.025 |
| 27B down | 17408 x 5120 | 0.3110 | 0.3059 | x1.017 |
| 27B in_proj_qkvz | 5120 x 16384 | 0.2965 | 0.2910 | x1.019 |
| 27B out_proj | 6144 x 5120 | 0.1115 | 0.1106 | x1.009 |
| 27B qkv | 5120 x 14336 | 0.2508 | 0.2463 | x1.018 |
| 27B lm_head | 5120 x 248320 | 4.203 | 4.107 | x1.023 |

The GEMV is DRAM-bound in both variants (about 80 GB/s on the large shapes), so
the gain is the smaller scale traffic (about 3% fewer bytes). (This table predates the
step-pair scale layout; the 2026-12-04 runs in
[../docs/ptl_xe3_results.md](../docs/ptl_xe3_results.md) agree within noise.)

**Prefill.** The FP8-domain decode does not pay off in the GEMM: the `sel` decode is only 4
instructions per register and the GEMM is DPAS-bound, so `-DGEMM_F8DQ` measured 6.87 vs
4.52 ms (M = 1024, 17408 x 5120). With the default upconverted-scale `sel` path the E4M3 GEMM
matches fp16 scales: 40.4-41.8 TFLOPS on the four 27B shapes (fp16 scales 40.1-42.4); see
[../docs/ptl_xe3_results.md](../docs/ptl_xe3_results.md).
