#!/bin/bash
# SFC order per GEMM (MK_PF_SFC_MASK bits: 0 GDN w1, 1 wo, 2 gate_up, 3 down, 4 attention w1)
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
hostname
for n in ${NS:-2048 8192}; do
    export MK_MAXPOS=$((n + 256)) MK_PF_MAX=$((n > 2048 ? n : 2048)) MK_PF_SFC=1
    for m in 1f 1e 1c 04 1f 1e; do
        echo "$n mask=$m $(MK_PF_SFC_MASK=$m MK_PF_BENCH=1 ./bonsai $G out/ids_$n.txt 2 2>&1 >/dev/null | grep -oE 'best [0-9.]+ ms, median [0-9.]+ ms')"
    done
done
