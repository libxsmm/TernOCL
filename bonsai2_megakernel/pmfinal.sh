#!/bin/bash
# final: default (prefill megakernel) and kernel train, 3 runs x 256 tokens each, tokens vs OV reference
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
for mk in 1 0; do
    echo "MK_PF_MK=$mk"
    for r in 1 2 3; do MK_PF_MK=$mk ./bonsai $G out/ids.txt 256 2>&1 >out/gen_256_$mk.txt | grep prompt; done
    python run.py cmp out/gen_256_$mk.txt out/ref_256.txt
    MK_PF_MK=$mk MK_PF_BENCH=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep pfbench
done
cmp out/gen_256_1.txt out/gen_256_0.txt && echo "megakernel tokens == kernel-train tokens"
