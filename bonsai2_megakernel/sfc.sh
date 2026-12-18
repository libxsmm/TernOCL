#!/bin/bash
# long-prompt megakernel GEMMs: dynamic queue in row-major vs SFC (generalized Hilbert) virtual work-group order
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
hostname
for n in ${NS:-1024 2048 4096 8192}; do
    export MK_MAXPOS=$((n + 256)) MK_PF_MAX=$((n > 2048 ? n : 2048))
    for s in 0 1 0 1; do
        echo "$n sfc=$s $(MK_PF_SFC=$s MK_PF_BENCH=1 ./bonsai $G out/ids_$n.txt 2 2>&1 >/dev/null | grep -oE 'best [0-9.]+ ms, median [0-9.]+ ms|error.*')"
    done
    for s in 0 1; do MK_PF_SFC=$s ./bonsai $G out/ids_$n.txt 16 2>/dev/null >out/sfc_${n}_$s.txt; done
    echo -n "tokens sfc vs row-major: "; python run.py cmp out/sfc_${n}_1.txt out/sfc_${n}_0.txt
done
if [[ -n $TSN ]]; then
    for s in 0 1; do
        echo "--- TS $TSN sfc=$s"
        MK_MAXPOS=$((TSN + 256)) MK_PF_MAX=$TSN MK_PF_SFC=$s MK_PF_TS=1 ./bonsai $G out/ids_$TSN.txt 2 2>&1 >/dev/null |
            grep -E "pfts\] (prefill|G gu|G down|G ab|G wo|A gu|A down|A w1|A wo)"
    done
fi
