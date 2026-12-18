#!/bin/bash
# prefill megakernel with the kernel train's exact GEMM configs vs the swept configs vs the kernel train
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
MK_PF_MK=1 MK_PF_TRAINCFG=1 MK_PF_CHECK=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep -E "train config|check\] layers (1|64):"
for r in 1 2; do
    echo "train-config megakernel: $(MK_PF_MK=1 MK_PF_TRAINCFG=1 MK_PF_BENCH=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep pfbench)"
    echo "swept-config megakernel: $(MK_PF_MK=1 MK_PF_BENCH=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep pfbench)"
    echo "kernel train:            $(MK_PF_MK=0 MK_PF_BENCH=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep pfbench)"
done
MK_PF_MK=1 MK_PF_TRAINCFG=1 MK_PF_TS=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep -E "pfts\] (A|G) (w1|ab\+w1|wo|gu|down) |sum|prefill"
MK_PF_MK=1 MK_PF_TS=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep -E "pfts\] (A|G) (w1|ab\+w1|wo|gu|down) |sum|prefill"
MK_PF_MK=1 MK_PF_TRAINCFG=1 ./bonsai $G out/ids.txt 256 2>&1 >out/gen_256.txt | grep prompt; python run.py cmp out/gen_256.txt out/ref_256.txt
