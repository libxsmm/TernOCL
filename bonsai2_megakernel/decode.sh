#!/bin/bash
# decode: 128 tokens after 60 .. 8192 prompt tokens; tokens vs OV int8 (out/ov128_N.txt); phase profile at the longest
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
for n in ${NS:-60 1024 2048 4096 8192}; do
    f=out/ids_$n.txt; [[ $n == 60 ]] && f=out/ids.txt
    export MK_MAXPOS=$((n + 256)) MK_PF_MAX=$((n > 2048 ? n : 2048))
    ./bonsai $G $f 128 2>&1 >out/dec_$n.txt | grep -E "prompt|error|too long" | sed "s/^/$n: /"
    echo -n "   vs OV int8: "; python run.py cmp out/dec_$n.txt out/ov128_$n.txt
done
n=${TSN:-8192}; f=out/ids_$n.txt; [[ $n == 60 ]] && f=out/ids.txt
MK_OPTS=-DTS MK_MAXPOS=$((n + 256)) MK_PF_MAX=$((n > 2048 ? n : 2048)) MK_TS=1 ./bonsai $G $f 32 2>&1 >/dev/null | grep "\[ts\]"
