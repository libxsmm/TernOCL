#!/bin/bash
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR
for o in "" "-DNO_GEMV" "-DNO_P2" "-DNO_FWHT" "-DNO_GEMV -DNO_P2 -DNO_FWHT" "-DSYNC_DEV_BARRIER"; do
  echo "== [$o]"; MK_OPTS="$o" ./bonsai $W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf out/ids.txt ${N:-32} 2>&1 >/dev/null | grep "decode\|spill"
done
