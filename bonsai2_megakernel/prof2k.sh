#!/bin/bash
# per-kernel device time at 2048 prompt tokens: kernel train vs OV int8 prefill (unitrace)
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
source /swtools/intel-gpu/latest/intel_gpu_vars.sh >/dev/null 2>&1
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
N=${N:-2048}
rm -rf out/utl; mkdir -p out/utl/train out/utl/ov
MK_PF_MK=0 MK_PF_BENCH=1 unitrace --opencl --device-timing -o out/utl/train/u ./bonsai $G out/ids_$N.txt 2 >/dev/null 2>out/utl/train.err
grep pfbench out/utl/train.err
f=$(ls out/utl/train/u* | head -1); echo "--- train (8 prefills)"; awk '/Device Timing Summary/{f=1} f' $f | sed 's/  */ /g' | head -24 | cut -c1-140
OV_GPU_TERNOCL_INT2_INT8_PREFILL=1 unitrace --opencl --device-timing -o out/utl/ov/u python run.py ttft --ids out/ids_$N.txt --int8 --vary --n 1 2>&1 | grep TTFT
f=$(ls -S out/utl/ov/u* | head -1); echo "--- OV int8 (4 generate calls)"; awk '/Device Timing Summary/{f=1} f' $f | sed 's/  */ /g' | head -40 | cut -c1-160
