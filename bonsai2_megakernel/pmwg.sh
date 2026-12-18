#!/bin/bash
# prefill megakernel at WG=1024 / 128 GRF vs WG=512 / 256 GRF, a few GEMM configs
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
MK_PF_MK=1 MK_PF_WG=1024 MK_PF_CHECK=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep -E "check\] layers (1|64):|megakernel:"
for wg in 512 1024; do
    for c in 0x11516516 0x1150a514 0x11504514 0x1150a50a; do
        echo "wg $wg gcfg $c: $(MK_PF_MK=1 MK_PF_WG=$wg MK_PF_GCFG=$c MK_PF_BENCH=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep -E 'pfbench|spill [1-9]' | tr '\n' ' ')"
    done
done
MK_PF_MK=1 MK_PF_WG=1024 MK_PF_TS=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep pfts
