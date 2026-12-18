#!/bin/bash
# is the SFC order bit-exact? 128 tokens at 2K / 4K with MK_PF_SFC=0 vs the default, plus megakernel vs kernel train
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
for n in 2048 4096; do
    export MK_MAXPOS=$((n + 256)) MK_PF_MAX=$((n > 2048 ? n : 2048))
    MK_PF_SFC=0 ./bonsai $G out/ids_$n.txt 128 2>/dev/null >out/nosfc128_$n.txt
    MK_PF_SFC=0 MK_PF_DYN=0 ./bonsai $G out/ids_$n.txt 128 2>/dev/null >out/static128_$n.txt
    echo "== $n"
    echo -n "SFC vs no SFC (queue):      "; python run.py cmp out/gen128_${n}_1.txt out/nosfc128_$n.txt
    echo -n "SFC vs static round robin:  "; python run.py cmp out/gen128_${n}_1.txt out/static128_$n.txt
    echo -n "megakernel vs kernel train: "; python run.py cmp out/gen128_${n}_1.txt out/gen128_${n}_0.txt
    echo -n "kernel train vs OV int8:    "; python run.py cmp out/gen128_${n}_0.txt out/ov128_$n.txt
done
