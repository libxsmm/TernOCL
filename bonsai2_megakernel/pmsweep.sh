#!/bin/bash
# prefill megakernel: sweep tile cfg / map / stream-K per GEMM (others at the default), warm best-of-7 prefill
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
DEF=(20 20 10 20 17)  # cfg | map << 3 | sk << 5: GDN w1, wo, gate_up, down, attention w1
run() {  # field value
    local v=("${DEF[@]}"); v[$1]=$2
    local h=$(printf "0x%x" $((v[0] | v[1] << 6 | v[2] << 12 | v[3] << 18 | v[4] << 24)))
    local r=$(MK_PF_MK=1 MK_PF_GCFG=$h MK_PF_BENCH=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep -o "best [0-9.]* ms")
    echo "field $1 cfg $(($2 & 7)) map $((($2 >> 3) & 3)) sk $(($2 >> 5)): $r"
}
for c in 2 6 7 0 3; do for m in 1 2; do for k in 0 1; do run 2 $((c | m << 3 | k << 5)); done; done; done
for c in 4 6 3 1; do for m in 1 2; do for k in 0 1; do run 3 $((c | m << 3 | k << 5)); done; done; done
for c in 4 6 3; do for m in 1 2; do for k in 0 1; do run 1 $((c | m << 3 | k << 5)); done; done; done
for c in 4 1 6 2; do for m in 1 2; do run 0 $((c | m << 3)); done; done
for c in 1 4 6; do for m in 1 2; do for k in 0 1; do run 4 $((c | m << 3 | k << 5)); done; done; done
