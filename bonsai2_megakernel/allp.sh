#!/bin/bash
# prefill + decode (128 tokens) for 60 .. 8192 prompt tokens: megakernel / kernel train / OV int8, tokens vs OV
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
hostname
for n in ${NS:-60 1024 2048 4096 8192}; do
    f=out/ids_$n.txt; [[ $n == 60 ]] && f=out/ids.txt
    export MK_MAXPOS=$((n + 256)) MK_PF_MAX=$((n > 2048 ? n : 2048))
    echo "=== $n prompt tokens"
    echo "prefill megakernel:   $(MK_PF_MK=1 MK_PF_BENCH=1 ./bonsai $G $f 2 2>&1 >/dev/null | grep -oE 'best [0-9.]+ ms|error.*|too long.*')"
    echo "prefill kernel train: $(MK_PF_MK=0 MK_PF_BENCH=1 ./bonsai $G $f 2 2>&1 >/dev/null | grep -oE 'best [0-9.]+ ms|error.*|too long.*')"
    for mk in 1 0; do
        MK_PF_MK=$mk ./bonsai $G $f 128 2>&1 >out/gen128_${n}_$mk.txt | grep -E "prompt|error|too long" | sed "s/^/mk=$mk /"
    done
    python run.py ttft --ids $f --int8 --vary --n 128 2>&1 | grep TTFT | grep -v warm-up | tail -1
    python run.py ttft --ids $f --int8 --n 128 --out out/ov128_$n.txt 2>&1 >/dev/null | tail -0
    echo -n "megakernel vs OV int8: "; python run.py cmp out/gen128_${n}_1.txt out/ov128_$n.txt
    echo -n "train vs OV int8: "; python run.py cmp out/gen128_${n}_0.txt out/ov128_$n.txt
done
