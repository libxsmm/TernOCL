---
name: lnl-gpu-bench
description: 'Benchmark TernOCL OpenCL kernels (GEMV, MoE decode/prefill, BITCOS, int1, int2, int8 DPAS) on the Lunar Lake Arc 140V GPU (slurm partition lnl, pcl-lnl01). Use when running, tuning or reporting kernel performance on LNL: job submission, env setup, CPU pinning, pacing, read roofline (GB/s, % of roof), tile sweeps, offline compile checks with ocloc, result locations.'
---

# Lunar Lake (Arc 140V) kernel benchmarking BKM

## Access and build

* GPU node: slurm partition `lnl` (one node, `pcl-lnl01`). NFS home is shared, so build on the login node
  and run on the node with `sbatch -p lnl` (one job at a time; later jobs queue).
* Build: `make -C <variant>` (the Makefiles' `CXX ?= icpx` loses to make's default `g++`; both work).
  Env for builds and runs:
  ```bash
  unset LD_LIBRARY_PATH
  source /swtools/intel-gpu/latest/intel_gpu_vars.sh
  source /swtools/intel/2026.0/oneapi-vars.sh --force
  ```
* Offline compile check of a kernel without a GPU (login node): from the variant's `build/`,
  `ocloc compile -file k.cl -device lnl-m -options "-cl-std=CL3.0 -I . -D..."` (prints spills/errors).

## Measurement BKM

* Source [tools/lnl/common.sh](../../../tools/lnl/common.sh) in every job: env, `ZE_AFFINITY_MASK=0`, no IGC
  shader dumps, `PIN="taskset -c 4"` (host thread on E-core 4), `PACE` (idle s before each re-measure),
  `roof` (runs the read-BW probe), `bw <bytes> <us>` / `gib2gb <GiB/s>` -> "GB/s %roof %spec".
* Pin the host to E-core 4 and idle 10-15 s before each re-measure: after ~10 s of load PL1 lowers the GPU
  clock (steady state is 20-40% slower than burst). Pinning makes OpenMP host packing single-threaded
  (BITCOS drivers): only the setup gets slower.
* Weights must stream from DRAM: GEMVs rotate >= 2 GiB of distinct sets; MoE drivers walk `--sets 24`
  distinct layers. Device-event timing; tune tiles, then re-measure winners alternately 3x, median.
* **Read roofline:** `tools/lnl/build/bw_probe` (make -C tools/lnl): 99-100 GiB/s = **~107 GB/s**
  (78% of the 136.5 GB/s LPDDR5X-8533 spec). Report raw GB/s (1e9), % of this roof and % of spec.
* `sbatch` copies the batch script at submit time: edits after submission do not apply to queued jobs
  (sourced files like common.sh and the binaries/kernels are read at run time).
* Reorder the queue with `scontrol update jobid=<id> nice=100` (lowers that job's priority).
* `sbatch: error: Batch script is empty!` right after creating the script: resubmit.
* **Compare variants only within one job, alternating** (`moe_final.sh`): back-to-back sweeps drain the
  package power budget, and between jobs the same kernel drifts 5-10%. Use sweeps only to pick tiles.
* **Warm up >= 1 s** (`WARM_MS`, default 1000 in the MoE drivers): after the idle host setup the GPU clock
  ramps slowly; ALU-bound kernels (BITCOS) read 10-15% slow with a short warm-up, DRAM-bound int2 does not.

## Scripts (tools/lnl)

| script | what |
| --- | --- |
| `gemv_wls_zsweep.sh` | BITCOS GEMV (paper / wls / wls w/o LUT_T / wls+PFD2) vs int2 upcvt and int2 x int8, 32768 x 16384, z sweep |
| `moe_decode.sh` | MoE decode tile sweep + paced re-measure, `VARIANTS="name:bin@args,comma=space ..."`, `T=` |
| `moe_prefill.sh` | MoE prefill (T=1024) tile sweep + re-measure, same variant syntax |
| `moe_smoke.sh` | one correctness/timing run per MoE driver |
| `moe_final.sh` | final A/B: fixed tiles in the args (`,` = space, `+` = comma), ROUNDS alternating rounds, median; `MODE=decode|prefill` |

Submit: `VARIANTS=... sbatch -J name -o /data/nfs_home/egeorgan/ternocl_tune_moe/runs/%x_%j.out tools/lnl/<script>`.

## Reference numbers (Arc 140V, burst, see results in the variant READMEs)

* GEMV 32768 x 16384 M=1: int2 upcvt 1.37-1.39 ms (103 GB/s, 96% roof), int2 x int8 1.35 ms (105 GB/s, 98%),
  BITCOS wls (`-DLUT_T`, 32:1) 1.19 ms (z=0.30) .. 1.10 ms (z=0.50), x1.17-1.26 over int2 upcvt, 93-97% roof.
* MoE decode Qwen3-30B-A3B (E=128, top-8, H=2048, I=768), T=1, layer: int2 upcvt 106.6 us (94 GB/s, 88% roof),
  int2 x int8 99.2 us (95%), BITCOS wls 98.0 (z=0.30) .. 93.5 us (z=0.50) (81-86%), int1 59.2 us (84%).
* MoE prefill T=1024 (`--y16`): int2 upcvt 5.54 ms, int2 x int8 upfront 4.03 ms, int1 4.27 ms, BITCOS
  fp16 7.2 ms, BITCOS -> int2 + int8 6.57 ms (decode-bound).
