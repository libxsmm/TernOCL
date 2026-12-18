#!/bin/bash
# GEMM-only prefill megakernel (row phases compiled out) vs the full megakernel vs the train's GEMM kernels
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
source /swtools/intel-gpu/latest/intel_gpu_vars.sh >/dev/null 2>&1
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
gemms='pfts\] (A|G) (w1|ab\+w1|wo|gu|down) |sum|prefill'
for cfg in "" "MK_PF_TRAINCFG=1"; do
    echo "=== GEMM-only megakernel $cfg"
    env $cfg MK_PF_MK=1 MK_PF_NOROWS=1 MK_PF_TS=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep -E "$gemms"
    echo "=== full megakernel $cfg"
    env $cfg MK_PF_MK=1 MK_PF_TS=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep -E "$gemms"
done
echo "=== kernel train (unitrace, 8 warm prefills)"
rm -rf out/ut3; mkdir -p out/ut3
MK_PF_BENCH=1 MK_PF_MK=0 unitrace --opencl --device-timing -o out/ut3/u ./bonsai $G out/ids.txt 2 >/dev/null 2>&1
f=$(ls out/ut3/u* | head -1); awk '/Device Timing Summary/{f=1} f' $f | grep -E "int2_int8_gemm_mt|quant_a|pf_reduce" | sed 's/  */ /g' | cut -c1-120
