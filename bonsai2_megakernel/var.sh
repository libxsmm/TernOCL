#!/bin/bash
# var.sh body1.cl body2.cl ... : profile kernel body variants
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR
for b in "$@"; do
  cat bonsai_head.cl $b > bonsai.cl
  echo "== $b $VOPTS"
  MK_TS=1 MK_OPTS="-DTS $VOPTS" ./bonsai $W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf out/ids.txt 16 2>&1 >/dev/null | grep -E "${VGREP:-decode|P[1-5]}"
done
