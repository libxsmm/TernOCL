#!/bin/bash
# long-prompt megakernel: static vs dynamic (MK_PF_DYN) GEMM work-group queue
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
hostname
for n in ${NS:-2048 8192}; do
    export MK_MAXPOS=$((n + 256)) MK_PF_MAX=$((n > 2048 ? n : 2048))
    for d in 0 1; do
        echo "$n dyn=$d $(MK_PF_DYN=$d MK_PF_BENCH=1 ./bonsai $G out/ids_$n.txt 2 2>&1 >/dev/null | grep -oE 'best [0-9.]+ ms|error.*')"
        MK_PF_DYN=$d ./bonsai $G out/ids_$n.txt 16 2>/dev/null >out/dyn_${n}_$d.txt
    done
    echo -n "tokens dyn vs static: "; python run.py cmp out/dyn_${n}_1.txt out/dyn_${n}_0.txt
done
[[ -n $TSN ]] && MK_MAXPOS=$((TSN + 256)) MK_PF_MAX=$TSN MK_PF_DYN=1 MK_PF_TS=1 ./bonsai $G out/ids_$TSN.txt 2 2>&1 >/dev/null | grep pfts
