#!/bin/bash
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR
cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
MK_PF_BENCH=1 MK_PF_MK=0 ./bonsai $G out/ids.txt 8 2>&1 | grep pfbench
MK_PF_BENCH=1 ./bonsai $G out/ids.txt 8 2>&1 | grep pfbench
for r in 1 2 3; do ./bonsai $G out/ids.txt 256 2>&1 >out/gen_256.txt | grep decode; done
python run.py cmp out/gen_256.txt out/ref_256.txt
