#!/bin/bash
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
rm -rf out/ut; mkdir -p out/ut
unitrace --opencl --device-timing -o out/ut/u ./bonsai $W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf out/ids.txt 2 > /dev/null 2> out/ut/stderr.txt
grep prompt out/ut/stderr.txt
f=$(ls out/ut/u* | head -1); awk '/Device Timing Summary/{f=1} f' $f | grep -E "pf_|bonsai_token|Total Device" | sed 's/  */ /g' | cut -c1-120
