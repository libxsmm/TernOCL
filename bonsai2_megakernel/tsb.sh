#!/bin/bash
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
for f in out/ids_2048.txt out/ids_1024.txt out/ids.txt; do
    for v in "MK_PF_X=0" "MK_PF_TSBUILD=1"; do echo "$f $v: $(env $v MK_PF_BENCH=1 ./bonsai $G $f 2 2>&1 >/dev/null | grep -oE 'best [0-9.]+ ms')"; done
    echo "$f train: $(MK_PF_MK=0 MK_PF_BENCH=1 ./bonsai $G $f 2 2>&1 >/dev/null | grep -oE 'best [0-9.]+ ms')"
done
