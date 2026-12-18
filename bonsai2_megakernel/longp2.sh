#!/bin/bash
# OV int8 TTFT with a different prompt per run; prefill megakernel phase profile at 2048 tokens
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
for n in 60 1024 2048; do
    f=out/ids_$n.txt; [[ $n == 60 ]] && f=out/ids.txt
    python run.py ttft --ids $f --int8 --vary --n 8 2>&1 | grep TTFT | sed "s/^/varied: /"
done
MK_PF_TS=1 ./bonsai $G out/ids_2048.txt 2 2>&1 >/dev/null | grep pfts
