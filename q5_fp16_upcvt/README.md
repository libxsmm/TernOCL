# q5_fp16_upcvt

5-bit weights with the numbers of ggml's **Q5_0**, fp16 activations, fp16 DPAS, fp32 accumulation, on one layout for
decode (M = 1 .. 8) and prefill:

    C[m,n] = DT( epi( sum_g d[g,n] * sum_{k in g} A[m,k] * (q[k,n] - 16) ) ),  q in 0..31, one fp16 d per 32 K

Q5_0 blocks are repacked at load time ([main.cpp](main.cpp), `pack_q5_0`, is the reference for integrations); the
numbers are unchanged, so a KLD measured with Q5_0 carries over. 5.5 bits per weight (fp16 scales) or 5.25
(`-DFP8S`: E4M3 scales, x a per-tensor power of two `SCALE_MUL`; changes the numbers, re-measure KLD).

## Layout (per column, per 32-row group: 16 + 4 + 2 bytes)

| array | shape | contents |
| --- | --- | --- |
| `B4` | uint32 `[K/8, N]` | low 4 bits of q; word (k8, n): bits 4i.. = row 8 k8 + 2i, bits 16+4i.. = row 8 k8 + 2i + 1 |
| `B1` | uint32 `[K/32, N]` | bit 4 of q; register pair p (rows 4p .. 4p + 3 of the group), rho = p < 4 ? p : p + 4: rows 4p, 4p+1, 4p+2, 4p+3 at bits (4, 20, 8, 24) + rho mod 32 |
| `D` | fp16 `[K/32, N]` | d; `-DFP8S`: uint32 `[K/128, N]`, byte g = E4M3 scale of group 4s + g |

All are `[rows, N]` word arrays: per 128-K step and 16-column block, three 2D block reads. `--batch B` lays B
matrices of every operand back to back (MLA's per-head `attn_k_b`: one launch for 64 heads).

## Decode to the fp16 operand

Each fp16 B register holds rows 2r, 2r+1 of one column (low / high half). The 5-bit q goes into the low mantissa bits
of a power of two where fp16 counts in integer steps, so one fp16 subtract gives q - 16 exactly:

* even registers: `0x6400 | q` = 1024 + q (nibble at bits 0..3, bit 4 of q at bit 4), subtract 1040;
* odd registers, decoded in place at bits 4..7: `0x5400 | q << 4` = 64 + q, subtract 80;
* nibbles 2, 3 share one `shr 8` per B4 word; one rotate of B1 serves both registers of a pair.

Per 2 weights: two `bfn` on 16-bit lanes with immediate masks and one packed fp16 `add` (inline vISA), plus 11
shifts / rotates per 32 rows. The GEMV keeps q - 16 exact in the operand and applies d to the fp32 DPAS partial of
each 32-group; the GEMM folds d into the operand (one packed `mul`).

## Kernels

| kernel | use | knobs |
| --- | --- | --- |
| `q5_fp16_upcvt_gemv` | M = 1 .. 8 (decode, speculative / MTP) | `SGM` rows per sub-group, `NSG_N` (`--nsg`), `LS` K-slices reduced through SLM (`--ls`), `U` |
| `q5_fp16_upcvt_gemm_mt` | prefill | `MT_M`, `MT_N`, `WG_M`, `WG_N`, `PF` weight prefetch (default 1), 256 GRF |

Epilogues and fp32 output as the other variants (`--postop`, `--out-f32`). `TERNOCL_SELECT_KERNELS` selects one
kernel per program.

## Build, validate, run

```bash
make CXX=g++
bash validate.sh      # 53 cases: GEMV M = 1, 2, 4 on all shapes, GEMM, E4M3, epilogues, batched, 5 negative controls
./build/q5_fp16_upcvt_ocl --m 1 --k 4096 --n 154880 --out-f32 --nsg 2 --ls 4
../tools/ptl/bench.sh q5_fp16_upcvt 1 8192 4096 --iters 200 --nsg 4 --ls 2      # pinned BKM timing
```

## Tuned flags (Panther Lake iGPU)

| case | flags |
| --- | --- |
| M = 1, 2, K >= 1536, N >= 1536 | `--nsg 2 --ls 4` (or `--nsg 4 --ls 2`, equal within 2%) |
| M = 4 | `--nsg 2 --ls 8` |
| K = 4096, N <= 128 | `--nsg 1 --ls 16` |
| K = 128 / 256 | `--nsg 2 --ls 1` |
| prefill | `--mt-m 32 --mt-n 32 --wg-m 16 --wg-n 2` (K = 8192); `--wg-m 8 --wg-n 2` (K = 1536, 4096) |

## Results (Panther Lake iGPU, pinned, read roofline 74.1 GiB/s)

Decode, fp16 scales (bf16 time = the same shape's bf16 bytes at the roofline, for scale):

| tensor (K x N) | M = 1 | M = 2 | M = 4 | E4M3, M = 1 | bf16 at roofline |
| --- | --- | --- | --- | --- | --- |
| output head 4096 x 154880 (fp32 out) | 5.38 ms, 102% | 5.38 ms | 5.40 ms | 5.17 ms | 16.0 ms |
| attn_output 8192 x 4096 | 0.302 ms, 96% | 0.304 ms | 0.329 ms, 88% | 0.299 ms | 0.84 ms |
| 4096 x 1536 | 59.3 us, 92% | 61.4 us | 69.5 us, 79% | 57.4 us | 158 us |
| 1536 x 4096 | 58.5 us, 93% | 59.9 us | 70.1 us, 78% | 56.8 us | 158 us |
| 4096 x 512 | 23.4 us, 78% | 27.3 us | 28.4 us, 65% | 21.7 us | 53 us |
| 4096 x 128 / 64 / 32 | 7.7 / 4.9 / 3.7 us | | | | 13 / 7 / 3 us |
| 128 x 8192 | 11.1 us | | | | 26 us |
| 256 x 512 | 3.6 us | | | | 3 us |
| 64 x (256 x 512), batched | 75.6 us, 97% | | | | 210 us |

* The head and attn_output (80% of the bytes) run at the read roofline: 2.9x less time than bf16 at its roofline.
* The K = 128 .. 256 and N <= 128 matrices take 3.6-11 us, i.e. launch-bound; fusing or batching them is the lever.
* M = 2 costs nothing over M = 1; M = 4 costs 0-9% on the large tensors.

Prefill (M = 1024, fp16 scales):

| tensor (K x N) | time | TFLOPS |
| --- | --- | --- |
| attn_output 8192 x 4096 | 1.91 ms | 36.0 |
| 4096 x 1536 | 0.356 ms | 36.2 |
| 1536 x 4096 | 0.328 ms | 39.3 |
| 4096 x 512 | 0.164 ms | 26.1 |
| 4096 x 128 | 0.114 ms | 9.4 |

73-80% of the 49 TFLOPS fp16 DPAS peak on the large shapes. With no decode at all (raw words as the operand, a timing
ceiling) the same loop reaches 38 TFLOPS against 46.6 for the 1-bit kernel: the limit is the 5.5x larger weight
stream per step, not the decode. What mattered:

* inline vISA for the packed fp16 subtract / multiply and the `bfn` (IGC split the `half2` ops into per-half moves:
  16.2 -> 26.1 TFLOPS);
* full unrolling (64-row tiles kept the accumulators in scratch memory: 2.9 TFLOPS);
* M-tall work-groups sharing the weight tile (16x2 or 8x2 sub-groups: 26 -> 36 TFLOPS), weight prefetch (+5%).
