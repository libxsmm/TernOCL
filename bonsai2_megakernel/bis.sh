#!/bin/bash
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR
for v in a b; do
  cat bonsai_head.cl bonsai_bisect_$v.cl > bonsai.cl
  ./bonsai $W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf out/ids.txt 16 2>/dev/null > out/bis_$v.txt
  echo "$v: $(python run.py cmp out/bis_$v.txt out/ref_64.txt)"
done
