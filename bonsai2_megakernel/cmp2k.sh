#!/bin/bash
# 2048 tokens: megakernel phase timestamps vs kernel-train (fused residual) unitrace, same node
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
source /swtools/intel-gpu/latest/intel_gpu_vars.sh >/dev/null 2>&1
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
N=${N:-2048}; F=$F; [[ $N == 60 ]] && F=out/ids.txt
MK_PF_MK=1 MK_PF_TS=1 ./bonsai $G $F 2 2>&1 >/dev/null | grep pfts
rm -rf out/utc; mkdir -p out/utc
MK_PF_MK=0 MK_PF_BENCH=1 unitrace --opencl --device-timing -o out/utc/u ./bonsai $G $F 2 >/dev/null 2>out/utc/err
grep pfbench out/utc/err
f=$(ls out/utc/u* | head -1); awk '/Device Timing Summary/{f=1} f' $f | sed 's/  */ /g' | grep -E "^ ?[a-z_0-9]+, " | head -20 | cut -c1-100
