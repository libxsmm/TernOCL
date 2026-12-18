#!/bin/bash
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR
cat bonsai_head.cl bonsai_body.cl > bonsai.cl
[[ -s out/ref_256.txt ]] || python run.py ref --ids out/ids.txt --n 256 --out out/ref_256.txt 2>&1 | head -2
for r in 1 2 3; do ./bonsai $W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf out/ids.txt 256 2>&1 >out/gen_256.txt | grep decode; done
python run.py cmp out/gen_256.txt out/ref_256.txt
python run.py text --ids out/gen_256.txt > out/gen_256_text.txt
