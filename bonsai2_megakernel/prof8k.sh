#!/bin/bash
# 8192-token prompt: megakernel per-phase (MK_PF_TS) vs kernel train per-kernel (unitrace)
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
source /swtools/intel-gpu/latest/intel_gpu_vars.sh >/dev/null 2>&1
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
N=${N:-8192}
export MK_MAXPOS=$((N + 256)) MK_PF_MAX=$N
hostname
MK_PF_MK=1 MK_PF_BENCH=1 ./bonsai $G out/ids_$N.txt 2 2>&1 >/dev/null | grep pfbench
MK_PF_MK=0 MK_PF_BENCH=1 ./bonsai $G out/ids_$N.txt 2 2>&1 >/dev/null | grep pfbench
MK_PF_TS=1 ./bonsai $G out/ids_$N.txt 2 2>&1 >/dev/null | grep pfts
rm -rf out/ut8; mkdir -p out/ut8
MK_PF_MK=0 MK_PF_BENCH=1 unitrace --opencl --device-timing -o out/ut8/u ./bonsai $G out/ids_$N.txt 2 >/dev/null 2>out/ut8.err
f=$(ls out/ut8/u* | head -1); echo "--- train (unitrace, all bench prefills)"; awk '/Device Timing Summary/{f=1} f' $f | sed 's/  */ /g' | head -24 | cut -c1-140
