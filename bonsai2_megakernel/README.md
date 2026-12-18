# Bonsai 2 27B megakernels for Intel Arc Pro B70 (Xe2)

Two persistent OpenCL megakernels run the ternary **Bonsai 2 27B** end to end on an Arc Pro B70:

* **`prefill_mk`**: one launch per prompt, for all M prompt rows (int8 GEMMs).
* **`bonsai` decode kernel**: one launch per generated token (int2 GEMVs).

Both reuse TernOCL's int2 / int8 math (this repo), so the greedy output matches OpenVINO, and both
are faster than OpenVINO at every prompt length from 60 to 8K tokens.

Model: `Ternary-Bonsai-2-27B-PQ2_0.gguf`, GGUF arch `qwen35`. It has 48 Gated-DeltaNet (GDN) +
16 full-attention layers, PQ2_0 ternary weights, and a Prism Hadamard rotation before every matrix.

## Results (pcl-zen4, Arc Pro B70, OpenVINO master + TernOCL, greedy)

| input tokens | prefill TTFT: megakernel / OV int8 | speedup | decode ms/token: megakernel / OV | speedup |
| --- | --- | --- | --- | --- |
| 60   | 31.3 / 42.4 ms     | 1.35x | 15.8 / 17.8 | 1.13x |
| 1K   | 369.1 / 412.7 ms   | 1.12x | 16.5 / 18.1 | 1.10x |
| 2K   | 749.5 / 857.2 ms   | 1.14x | 17.1 / 18.3 | 1.07x |
| 4K   | 1552.4 / 1762.9 ms | 1.14x | 17.4 / 18.5 | 1.06x |
| 8K   | 3237.9 / 3600.6 ms | 1.11x | 18.2 / 19.2 | 1.05x |

* Decode on pcl-arl01 with the 60-token chat prompt: OV master (#41181, llm_bench) gives 18.16 ms =
  55.1 tok/s. The megakernel gives 15.79 ms = 63.3 tok/s (1.15x).
* Token checks vs OpenVINO int8 greedy: 256/256 at 60 tokens (chat prompt "Explain photosynthesis in two
  sentences."), 128/128 at 1K and 8K.
  * 2K: 32/128. Our separate-kernel path ("kernel train") gives exactly the megakernel's tokens, and both leave
    OV at token 32.
  * 4K: 81/128. The kernel train matches OV 128/128 there, and the megakernel differs from it from token 81.
  * These are floating-point accumulation-order differences in long greedy continuations.
* OV int8 prefill is enabled with `OV_GPU_TERNOCL_INT2_INT8_PREFILL=1`. OV TTFT is warm, and measured
  with `run.py ttft --vary`, which changes one token per run. A repeated prompt would hit OV's prefix
  cache and look 2.5x faster.

---

## BKM: install, build, run

### Quick start: one script, from an empty directory

```bash
git clone -b feature_bonsai2_megakernel https://github.com/libxsmm/TernOCL.git && cd TernOCL/bonsai2_megakernel
export WORK=$HOME/bonsai2_mk            # OV + GenAI build, venv, model and outputs go here (~45 GB)
./setup_and_run.sh deps ov model build  # tools check, OV + GenAI master build (~25 min on 100+ cores), 7.2 GB model, engine
./setup_and_run.sh run                  # on a B70: 60-token chat prompt, 256 tokens, compare with OV greedy -> 256/256
NS="60 1024 2048 4096 8192" ./setup_and_run.sh bench   # prefill + decode vs OV int8 prefill, tokens vs OV
```

* On the PCL cluster, run `run` and `bench` on a B70 node:
  `srun -p b70 -w pcl-zen4 -n1 --exclusive -t 60 ./setup_and_run.sh run bench`.
* Each stage skips work that is already done. The script header lists every option (`WORK`, `GPU_VARS`,
  `JOBS`, `NS`, `ZE_AFFINITY_MASK`).
* Dependencies:
  * Linux with an Intel Xe2 GPU (tested on Arc Pro B70 = BMG-G31, 32 Xe cores).
  * Intel compute-runtime with OpenCL + IGC (tested 26.44); `ocloc` for the spill check.
  * The OpenCL ICD loader (`ocl-icd`).
  * GCC with C++17 + OpenMP (tested 14.3), CMake >= 3.26, Ninja, git, Python >= 3.11 (tested 3.12).
* The kernels come from this TernOCL checkout (`../int2_fp16_upcvt`, `../int2_via_int2_x_int8_dpas`, `../common`).
  OpenVINO + GenAI are needed only for the tokenizer, the reference output and the OpenVINO baseline.
* BKMs the script applies:
  * Source the GPU runtime vars (`/swtools/intel-gpu/latest/intel_gpu_vars.sh`).
  * Clear `$@` before OV's `setupvars.sh`.
  * Keep `huggingface_hub < 2` and remove pip's OpenVINO wheels from the venv.
  * Check that the decode kernel doesn't spill.
  * Use warm prefill timing.
  * Enable OV int8 prefill with `OV_GPU_TERNOCL_INT2_INT8_PREFILL=1`, and vary the prompt per OV run (prefix cache).
  * Size `MK_PF_MAX` / `MK_MAXPOS` to the prompt.

The sections below are the manual steps the script automates.

### 1. OpenVINO + GenAI (the reference, the tokenizer, and the TernOCL sources)

Follow OpenVINO's `src/plugins/intel_gpu/docs/ternocl_int2_bonsai2_from_scratch.md`; a copy of the
steps used here is in `setup/`.

```bash
# setup/env.sh: WORK is the top directory; everything else lives below it
export WORK=$HOME/bonsai2_b70 OV_ROOT=$WORK/openvino ZE_AFFINITY_MASK=0
mkdir -p $WORK && cd $WORK
git clone https://github.com/openvinotoolkit/openvino.git && (cd openvino && git submodule update --init --recursive)
git clone --recursive https://github.com/openvinotoolkit/openvino.genai.git
python3 -m venv bench-venv   # + the llm_bench / who_what_bench requirements, huggingface_hub<2 (see the guide)
sbatch setup/build.sbatch    # cmake + ninja build of OV + GenAI + tokenizers (~25 min on bmtxb70/kini04)
                             # setup/rebuild.sbatch: incremental rebuild
hf download prism-ml/Ternary-Bonsai-2-27B-gguf Ternary-Bonsai-2-27B-PQ2_0.gguf --local-dir $WORK/bonsai2-gguf
```

* `setup/genai.sh` is the environment for every run: env.sh + Intel GPU runtime + OV setupvars + venv.
  It **must** source `/swtools/intel-gpu/latest/intel_gpu_vars.sh`, otherwise no GPU is found.
* Scripts that take arguments do `ARGS=("$@"); set --; source genai.sh; set -- "${ARGS[@]}"`, because
  setupvars parses `$@`.
* Pin `huggingface_hub<2` in the venv (transformers needs it).

### 2. Build the megakernel engine (login node is fine)

```bash
cd bonsai2_megakernel
g++ -O2 -std=c++17 -fopenmp -o bonsai bonsai.cpp -lOpenCL
```

Kernels are compiled at run time from this directory (`MK_DIR`) and from TernOCL (`TERNOCL`, the
`int2_fp16_upcvt` directory). `bonsai.cl` = `bonsai_head.cl` + `bonsai_body.cl`, concatenated by the
run scripts.

Offline compile / spill check (login node): `ocloc compile -file k.cl -device bmg -options "..."`.
For the decode kernel use `./spill.sh bonsai_body.cl` (and `SOPTS=-DDEC_LONG ./spill.sh bonsai_body.cl`).
It must report **no spill**.

### 3. Run (Slurm partition `b70`: pcl-zen4 / pcl-adl01 / pcl-arl01, Battlemage G31 = B70)

```bash
export WORK=... MK_DIR=$PWD TERNOCL=<TernOCL>/int2_fp16_upcvt BONSAI_GGUF=$WORK/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
source setup/genai.sh; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
python run.py ids --prompt "Explain photosynthesis in two sentences." --out out/ids.txt   # chat-templated ids
./bonsai $BONSAI_GGUF out/ids.txt 256 > out/gen.txt          # prefill megakernel + 256 decode launches
python run.py text --ids out/gen.txt                          # detokenize
python run.py ref  --ids out/ids.txt --n 256 --out out/ref.txt   # OV GenAI greedy reference
python run.py cmp out/gen.txt out/ref.txt                     # "common prefix 256/256"
```

* Long prompts: `python run.py longids --n 8192 --file README.md --out out/ids_8192.txt`, then
  `MK_PF_MAX=8192 MK_MAXPOS=8448 ./bonsai ...`.
* Running a script on a node:
  `timeout 1500 srun -p b70 -w pcl-zen4 -n1 --exclusive -t 25 ./allp.sh > out/allp.log 2>&1`.
  * `allp.sh`: prefill + 128-token decode, megakernel vs OV int8, plus token comparison at 60..8192.
  * `decode.sh`: decode vs context.
  * `prof8k.sh`: per-phase profile at 8K.
  * `e2e.sh`: tokenize, reference, engine, compare.
* OV timing: `python run.py ttft --ids F --int8 --vary --n N [--out ids]`.

### Useful env knobs (host `bonsai.cpp`)

| knob | effect |
| --- | --- |
| `MK_PF_MK=0` | prefill with the kernel train (separate kernels) instead of the prefill megakernel |
| `MK_PF_BENCH=1` | warm prefill timing only: `[pfbench] ... best X ms` |
| `MK_PF_TS=1` | per-phase prefill breakdown from in-kernel cycle counters (`[pfts]`, slowest/fastest work-group) |
| `MK_TS=1` | per-phase decode breakdown |
| `MK_PF_CHECK=1` | compare the prefill megakernel's activations with the kernel train |
| `MK_PF_GEMMBENCH`, `MK_PF_ATTNBENCH` | isolated GEMM / attention benchmarks on the real weights |
| `MK_PF_MAX`, `MK_MAXPOS` | max prompt rows (default 2048), max context (default 4096) |
| `MK_PF_DYN=0` | long-prompt GEMMs with static round-robin instead of the dynamic tile queue |
| `MK_PF_SFC=0`, `MK_PF_SFC_MASK` | queue in row-major instead of SFC (Hilbert) order; per-GEMM bit mask (hex) |
| `MK_DEC_LONG_POS` | position from which the flash-decoding token kernel is used (default 3072) |
| `MK_PF_GCFG[_L]`, `MK_PF_WGCFG[_L]` | override the GEMM tile / work-group configs of the short / long prefill kernel |
| `MK_PF_REDUCE=1` | kernel train: separate residual reduce instead of the fused POSTOP 5 epilogue |
| `MK_NO_WARMUP=1` | skip the warm-up prompt (the first prefill then pays ~13 ms weight first-touch) |

---

## Design: decode megakernel (`bonsai_head.cl` + `bonsai_body.cl`)

* **One launch per token.** G = 32 work-groups x 1024 work-items: one work-group per Xe core,
  64 sub-groups each (2048 in total).
  * There are 322 grid barriers per token: embedding, 5 phases x 64 layers, head.
  * Barrier = a monotonic device-scope atomic counter; lane 0 adds with release and spins with acquire.
    It costs ~0.45 us, against 4 us for a device-scope `work_group_barrier`.
* **Phases per layer.**
  * P1: RMSNorm + Hadamard, then the merged in-projection (GDN qkv|z 16384 rows / attention q|k|v 14336).
  * P2: GDN conv1d + gated delta rule (fp32 state, 6 MB per layer), or attention.
  * P3: gated norm / attention combine + gate, Hadamard, output projection added into the residual.
  * P4: post-norm + Hadamard, gate|up (34816 rows).
  * P5: SwiGLU + Hadamard, down added into the residual.
  * Head: norm + lm_head + argmax inside the kernel. The last work-group (atomic ticket) writes the
    token, and the next launch reads it on the device.
* **GEMV.** TernOCL's `dq_word` (inline vISA ternary decode) + fp16 DPAS `step`, included unchanged.
  * Weights are repacked at load into 8x16-word tiles (2048 weights + 16 fp16 scales).
  * The tile space is cut into 2048 equal contiguous ranges, one per sub-group, with no work-group
    barriers; partial sums are combined with fp32 atomics.
  * Tiles are stored time-ordered (`phys = i*T + t`) so synchronized starts don't camp on one DRAM
    channel (442 -> 526 GB/s).
  * The first 2 tiles of the next GEMV are loaded before the barrier.
  * Measured 530-590 GB/s (peak 608).
* **Hadamard.** Shuffle-free FWHT through padded SLM: 0.9 us for 5 blocks, vs 3 us per block with
  `sub_group_shuffle_xor`. Every work-group computes it redundantly. Hadamard signs are folded into the
  norm weights, alpha/beta and the up rows on the host.
* **Long context.**
  * P2 is flash-decoding: 64-key chunk tasks over all sub-groups (`sg*G+wg` interleave); the 6 query
    heads per KV head are the DPAS rows; K uses transposing 2D reads and V transform reads; the current
    token is an extra partial.
  * P2b is a distributed combine with one extra grid barrier, used once `pos/32+1 >= ATT_DIST_MIN` (8).
  * The flash-decoding code is a second token kernel (`-DDEC_LONG`), used from `MK_DEC_LONG_POS` = 3072.
  * 8K: 25.0 -> 18.2 ms/token.

## Design: prefill megakernel (`prefill_mk.cl`, `pm_gemm.clh`, `pm_tile.clh`, `pm_rows.clh`, `fattn*.clh`)

* **One persistent launch** of 32 work-groups x 512 work-items (256 GRF).
  * 625 grid barriers at 60 tokens (641 in the long kernel), ~0.3 ms in total.
  * It writes the KV cache, GDN states and conv windows in the decode layout. A head-only decode launch
    (`flags & 4`) then emits the first token.
* **Per layer:** norm·H·q8 rows → in-proj GEMM → GDN prep/scan/out or attention → out-proj GEMM (+residual)
  → norm·H·q8 → gate|up GEMM → SwiGLU·H·q8 → down GEMM (+residual).
* **GEMMs** = TernOCL `int2_int8_gemm_mt` QMODE 0 tiles as device functions (`pm_tile.clh`).
  * Only the used tile shapes are instantiated (`-DPM_CFGS`).
  * wo/down accumulate into the fp32 residual in the store.
  * Short kernel (M <= 512): tiles tuned at M=60 (gate_up 16x64, GDN w1 16x64, wo/down 8x64,
    attention w1 8x128, quad map).
  * Long kernel: OV's M >= 64 table (all 8x128 tiles, OV work-group grids) as virtual work-groups.
    These come from a **dynamic tile queue** (`pm_gemm_wg_dyn`): one device counter per GEMM at
    `ctr[64 + sync index]`, lid 0 does a `fetch_add`, and the next base is double-buffered in SLM.
  * **SFC order** (`-DPM_SFC`, default; `MK_PF_SFC=0` turns it off): the queue hands out the C blocks along a
    generalized Hilbert curve ("gilbert", as in libxsmm/sfc_ca_gemm).
    * The host builds one table per GEMM for the prompt length (curve position -> m-block, n-block) and uploads
      it once.
    * The ~64 blocks in flight then form a compact 2D patch that reuses A and B panels in L2, instead of one row
      of C that streams all of B again.
    * GEMMs at 2K: 512 -> 470 ms (1.09x); gate|up 257 -> 213 ms (1.21x).
    * End-to-end prefill: 1K 392 -> 368 ms, 2K 794 -> 745 ms, 4K 1618 -> 1534 ms, 8K 3414 -> 3234 ms.
    * Bit-exact: each block is still one sub-group with the same K loop.
    * `MK_PF_SFC_MASK` (hex, bit per GEMM) leaves some GEMMs in row-major order; all masks were within noise,
      so the default is all 5.
* **Row phases** (`pm_rows.clh`): SwiGLU / attention-out / GDN prep run as (row, 1024-block) tasks
  per sub-group, with the FWHT-1024 in registers. Norm and GDN-out stay one work-group per row.
* **GDN scan** (`pm_gdn_scan_t8`): 8 state columns per sub-group, the next token's k/q/v loaded
  under the math, and an 8-shuffle transpose-reduce.
* **Attention.**
  * Long kernel: DPAS flash attention (`fattn_wg.clh`, `FATTN_NT=16`). A team of 16 sub-groups does
    32 queries x 1 head, 128 keys per step.
    * Sᵀ = K·Qᵀ with K as the DPAS A operand (plain 2D reads, OV's orientation) and Qᵀ B-tiles in SLM.
    * 4 DPAS chains, scores in padded SLM, S·V 16 dims per sub-group.
  * Short kernel: SLM two-pass attention.
* **Two builds.** Short (M <= 512) and long (`-DPM_FATTN -DPM_ROW_NOINLINE -DTS -DPM_DYN`).
  In the long kernel the row phases are `noinline` subroutines; this keeps the GEMM loops' ISA identical
  to the GEMM-only build (2K: GEMMs 549 -> 495 ms). The `-DTS` timestamp stores in the grid barrier also
  make the long kernel faster (2K: 817 -> 799 ms).

---

## How we got there (chronological)

1. **Decode v1-v6.** One persistent kernel per token, from 1,000 launches.
   * v3 reached 62.9 tok/s, token-exact.
   * Swizzled time-ordered tiles, the shuffle-free FWHT, cheap barriers, host sign folding and register
     diet gave v6 = 15.79 ms = 63.3 tok/s, 256/256 vs OV.
2. **Batched prefill** (`prefill.cl`, separate kernels).
   * 60-token prompt: 902 -> 110 ms.
   * Then TernOCL `int2_int8_gemm_mt` on a second weight copy ([K/16][N]) + int8 activations: 46.1 ms
     vs OV 47.0.
   * A warm-up prompt + state reset removed the first-touch cost: TTFT 32.5 vs OV 47.0.
3. **Prefill megakernel.** All of prefill in one launch.
   * 625 grid barriers = 0.3 ms.
   * GEMM tiles swept at M=60; only the used tile variants are instantiated.
   * Row phases rewritten as (row, block) tasks; the GDN scan got prefetch + transpose-reduce.
   * 31.3 ms at 60 tokens.
4. **Long prompts (up to 8K).**
   * The DPAS flash attention in OV orientation: 2K, 16 layers: 45 -> 16 ms (vs ~500 ms per-row before).
   * OV's M >= 64 GEMM tiles, row phases as subroutines, TS build, fused residual in the kernel train.
   * Ahead of OV up to 4K.
5. **Long-context decode.** P2b distributed combine + flash-decoding second kernel: 8K 25.0 -> 18.2 ms/token
   (OV 19.2).
6. **8K prefill.** The per-phase profile (`prof8k.sh`) showed gate_up with a 124 ms slowest-vs-fastest
   work-group spread from the static round-robin. The dynamic tile queue gives 3611 -> 3408 ms, ahead
   of OV (3592).
7. **SFC order of the GEMM C blocks.** The dynamic queue now walks a generalized Hilbert curve instead of
   row-major order: GEMMs 1.08-1.09x, gate|up 1.18-1.21x, prefill 5-7% faster at 1K-8K.
   Prefill vs OV int8 is now 1.11-1.14x from 1K to 8K.

## What did not work (dead ends, keep for reference)

* **Register pressure is everything.** The whole kernel shares one register allocation.
  * Decode: deeper preload (PRE > 2), batching the 3 GDN tasks of a work-group, unrolled staging
    loops, hoisted alpha/beta loads and per-thread arrays in P5 all slowed *every* GEMV phase.
  * Decode: 512-item work-groups (128 or 256 GRF) are slower, because the SLM allows only one
    work-group per core.
  * Prefill: WG=1024 at 128 GRF spills.
* **L2 prefetch** of the next GEMV's tiles (prefetch builtin or 2D block prefetch) always hurt.
* **Decode memory layout:**
  * Contiguous per-sub-group weight storage camps on DRAM channels under synchronized starts
    (fixed by the time-ordered layout).
  * `sub_group_shuffle_xor` FWHT costs 3 us per block.
  * Loop-carried global loads in prologues are latency-bound: fold constants on the host instead.
* **Prefill GEMM:**
  * Stream-K with atomics, split-K + fold, and stream-K with a deterministic fix-up all lost to
    plain tiles.
  * Unused tile variants or atomic paths in the binary slow all GEMMs by 10-20% (code size), so
    instantiate only what is used.
  * The kernel train's exact `gemm_mt` configs inside the persistent kernel (static assignment)
    lose: they rely on hardware dynamic dispatch. This motivated the dynamic tile queue.
* **Prefill rows:**
  * Inlined row phases make IGC add `sync.allrd/allwr` in the GEMM loops (19 vs 9 syncs).
  * Stack calls for the row phases spill 27 KB.
  * Per-sub-group norm / GDN-out tasks were slower than one work-group per row.
* **Prefill attention:**
  * Per-sub-group flash attention (8 queries, transposing K reads): 19.6 ms vs 16.2 for the team version.
  * Prefetch, a split over head dims, and a 64-query tile were all worse.
  * Any extra attention code in the short kernel (DPAS team / per-sub-group / noinline / per-head
    tasks) slows its GEMMs more than it saves, so the short kernel keeps the SLM attention.
* **Long-context decode:** the flash-decoding code inside the short-context token kernel slows every
  phase, so it lives in a second kernel.
* **Correctness pitfall:** `if (..) break;` inside a `#pragma unroll` tile loop was miscompiled
  (rows 0-7 wrong).
* **Measurement pitfalls:**
  * The OV "41 ms TTFT" from llm_bench was an 8-token prompt.
  * OV TTFT on a repeated prompt is prefix-cached; use `--vary`.
  * Our first prefill is cold (~13 ms of weight first-touch): use the warm-up.

## Files

| file | content |
| --- | --- |
| `bonsai.cpp`, `cl_util.hpp`, `model.h`, `pm.h` | host engine: GGUF load, weight repack, kernel builds, prefill / decode drivers, benchmarks |
| `bonsai_head.cl`, `bonsai_body.cl` | decode megakernel (`cat` into `bonsai.cl`) |
| `prefill_mk.cl`, `pm_gemm.clh`, `pm_tile.clh`, `pm_rows.clh` | prefill megakernel |
| `fattn.cl`, `fattn.clh`, `fattn_wg.clh` | DPAS flash attention (kernel train + megakernel) |
| `prefill.cl`, `tern_epi/epilogue.clh` | kernel-train prefill; TernOCL POSTOP 5 epilogue (fused residual) |
| `pm_gemm_test.cl`, `pbench.*`, `ubench.*` | GEMM test kernel, micro-benchmarks (barrier, bandwidth) |
| `run.py` | tokenize / OV reference / detokenize / compare / OV TTFT / long prompt ids |
| `*.sh` | run, profile and sweep scripts (`allp.sh`, `decode.sh`, `prof8k.sh`, `dyn.sh`, `e2e.sh`, ...); a few old experiment scripts still hard-code paths |
| `setup/` | env / build scripts for OV + GenAI on the cluster |
| `slides/` | python-pptx builders of the slide deck (`build_combined_slides.py`); they need the reference template deck |
