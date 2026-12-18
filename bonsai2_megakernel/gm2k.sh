#!/bin/bash
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
for v in "MK_PF_X=0" "MK_PF_ROWNOINLINE=1" "MK_PF_NOROWS=1"; do
    echo "== $v"
    env $v MK_PF_MK=1 MK_PF_TS=1 ./bonsai $G out/ids_2048.txt 2 2>&1 >/dev/null | grep -E "pfts\] (A|G) (w1|ab\+w1|wo|gu|down) |pfts\] prefill" | awk '{print}'
done
