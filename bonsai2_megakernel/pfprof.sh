#!/bin/bash
# warm prefill: unitrace per-kernel totals of the kernel train (8 bench prefills), megakernel spill, TTFT
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
source /swtools/intel-gpu/latest/intel_gpu_vars.sh >/dev/null 2>&1
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
rm -rf out/ut2; mkdir -p out/ut2
MK_PF_BENCH=1 MK_PF_MK=0 unitrace --opencl --device-timing -o out/ut2/u ./bonsai $G out/ids.txt 2 > /dev/null 2> out/ut2/stderr.txt
grep pfbench out/ut2/stderr.txt
f=$(ls out/ut2/u* | head -1); awk '/Device Timing Summary/{f=1} f' $f | grep -E "pf_|gemm|quant|Total Device" | sed 's/  */ /g' | cut -c1-150
MK_PF_BENCH=1 MK_PF_MK=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep -E "megakernel|pfbench"
for mk in 0 1; do MK_PF_MK=$mk ./bonsai $G out/ids.txt 64 2>&1 >out/gen.txt | grep prompt; python run.py cmp out/gen.txt out/ref_64.txt; done
