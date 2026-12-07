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
PACE=6 bash bench.sh  # the q5 tables below (pinned BKM via ../tools/ptl/bench.sh); --fp8s for E4M3 scales
PACE=4 bash onednn_ref.sh   # the oneDNN columns (benchdnn; BENCHDNN=path/to/benchdnn)
```

## Tuned flags (Panther Lake iGPU)

| case | flags |
| --- | --- |
| M = 1, 2, K >= 1536, N >= 1536 | `--nsg 2 --ls 4` (or `--nsg 4 --ls 2`, equal within 2%) |
| M = 4 | `--nsg 2 --ls 8` |
| K = 4096, N <= 128 | `--nsg 1 --ls 16` |
| K = 128 / 256 | `--nsg 2 --ls 1` |
| prefill | `--mt-m 32 --mt-n 32 --wg-m 16 --wg-n 2` (K = 8192); `--wg-m 8 --wg-n 2` (K = 1536, 4096) |

## Results (Panther Lake iGPU, read roofline 74.1 GiB/s)

q5: [bench.sh](bench.sh), host thread on E-core 4, paced, >= 1 s warm-up, >= 2 GiB of rotating weights (decode) or
12 rotating sets (prefill), device-event mean. oneDNN: [onednn_ref.sh](onednn_ref.sh), benchdnn matmul (oneDNN main
57a00a6, `jit:gemm`), `--cold-cache=all`, same pinning and pacing, fp16 activations and output, symmetric weights:
f16 (the bytes of a bf16 tensor), s8 with one fp16 scale per output channel, s4 with fp16 scales per 128 or 32 K.
Bits per weight: q5 5.5, s4 g32 4.5, s4 g128 4.125, s8 row 8, f16 16. Times in ms.

Decode, M = 1:

| tensor (K x N) | q5 (% roofline) | oneDNN f16 | s8 row | s4 g128 | s4 g32 |
| --- | --- | --- | --- | --- | --- |
| output head 4096 x 154880 | **5.378** (102%) | 16.18 | 8.051 | 4.171 | 4.531 |
| attn_output 8192 x 4096 | **0.304** (95%) | 0.843 | 0.449 | 0.231 | 0.248 |
| 4096 x 1536 | **0.0572** (95%) | 0.164 | 0.0951 | 0.0538 | 0.0572 |
| 1536 x 4096 | **0.0570** (96%) | 0.162 | 0.0830 | 0.0485 | 0.0496 |
| 4096 x 512 | **0.0206** (89%) | 0.0580 | 0.0419 | 0.0304 | 0.0323 |
| 4096 x 128 | **0.0078** | 0.0210 | 0.0832 | 0.0108 | 0.0131 |
| 128 x 8192 | **0.0111** | 0.0282 | 0.0266 | 0.0591 | 0.0404 |
| 64 x (256 x 512), batched | **0.0759** (97%) | 0.2206 | 0.1173 | 0.0786 | 0.0785 |

Decode, M = 4 (speculative / MTP):

| tensor (K x N) | q5 | oneDNN f16 | s8 row | s4 g128 | s4 g32 |
| --- | --- | --- | --- | --- | --- |
| output head 4096 x 154880 | **5.396** | 16.20 | 8.860 | 6.826 | 6.972 |
| attn_output 8192 x 4096 | **0.314** | 0.844 | 0.434 | 0.452 | 0.460 |
| 4096 x 1536 | **0.0614** | 0.164 | 0.0953 | 0.1130 | 0.1135 |
| 1536 x 4096 | **0.0612** | 0.162 | 0.0905 | 0.0896 | 0.0915 |
| 4096 x 512 | **0.0236** | 0.0585 | 0.0427 | 0.0970 | 0.1176 |
| 4096 x 128 | **0.0107** | 0.0208 | 0.0387 | 0.0650 | 0.0835 |
| 128 x 8192 | **0.0137** | 0.0286 | 0.0280 | 0.0701 | 0.0451 |

Other q5 decode points: M = 2 within 0-11% of M = 1 on the tensors with N >= 512; 4096 x 64 / 32 at M = 1: 5.0 /
3.7 us; 256 x 512 at M = 1: 3.6 us; batched attn_k_b at M = 4: 0.080 ms; E4M3 scales at M = 1: 1-7% faster than
fp16 scales.

* M = 1, large tensors: q5 runs at the read roofline, 2.8-3.0x faster than oneDNN f16. oneDNN's int4 with group-32
  scales is 1.0-1.23x faster, i.e. q5 pays for its extra bit (5.5 vs 4.5 bits per weight, 1.22x the bytes) and
  nothing more. On 4096 x 512, 4096 x 128 and 128 x 8192 q5 is 1.6-3.6x faster than oneDNN int4 g32; the batched
  attn_k_b is equal.
* M = 4: q5 is faster than every oneDNN arm on every shape (head 1.29x, attn_output 1.46x vs int4 g32): q5 stays
  within 0-7% of its M = 1 time on the large tensors, oneDNN's int4 slows down 1.1-6.4x from M = 1 to M = 4.
* The K = 128 .. 256 and N <= 128 tensors take 3.6-14 us: launch-bound, fusing or batching them is the lever.

Prefill, M = 1024:

| tensor (K x N) | q5 (TFLOPS) | oneDNN f16 | s8 row | s4 g128 | s4 g32 |
| --- | --- | --- | --- | --- | --- |
| attn_output 8192 x 4096 | **1.915** (35.9) | 3.519 | 3.376 | 1.827 | 2.025 |
| 4096 x 1536 | **0.358** (36.0) | 0.469 | 0.665 | 0.386 | 0.450 |
| 1536 x 4096 | **0.327** (39.4) | 0.377 | 0.684 | 0.349 | 0.335 |
| 4096 x 512 | **0.164** (26.1) | 0.195 | 0.253 | 0.135 | 0.163 |
| 4096 x 128 | **0.114** (9.4) | | | | |

* q5 is 1.15-1.84x faster than oneDNN f16, on par with oneDNN int4 g32 (0.99-1.26x), and within 5-8% of int4 g128
  except 4096 x 512 (0.82x).
* 73-80% of the 49 TFLOPS fp16 DPAS peak on the large shapes. With no decode at all (raw words as the operand, a
  timing ceiling) the same loop reaches 38 TFLOPS against 46.6 for the 1-bit kernel: the limit is the 5.5x larger
  weight stream per step, not the decode. What mattered:
  * inline vISA for the packed fp16 subtract / multiply and the `bfn` (IGC split the `half2` ops into per-half
    moves: 16.2 -> 26.1 TFLOPS);
  * full unrolling (64-row tiles kept the accumulators in scratch memory: 2.9 TFLOPS);
  * M-tall work-groups sharing the weight tile (16x2 or 8x2 sub-groups: 26 -> 36 TFLOPS), weight prefetch (+5%).
