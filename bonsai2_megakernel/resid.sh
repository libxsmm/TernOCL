#!/bin/bash
# kernel train: residual add fused into the int8 GEMM store (default) vs pf_reduce (MK_PF_REDUCE=1)
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
for f in out/ids.txt out/ids_1024.txt out/ids_2048.txt; do
    for v in "MK_PF_X=0" "MK_PF_REDUCE=1"; do
        echo "$f $v: $(env $v MK_PF_MK=0 MK_PF_BENCH=1 ./bonsai $G $f 2 2>&1 >/dev/null | grep -oE 'best [0-9.]+ ms|error.*|fail.*')"
    done
done
MK_PF_MK=0 ./bonsai $G out/ids.txt 256 2>&1 >out/gen_256.txt | grep prompt; python run.py cmp out/gen_256.txt out/ref_256.txt
MK_PF_MK=0 ./bonsai $G out/ids_2048.txt 32 2>&1 >out/gen_2048_r.txt | grep prompt; python run.py cmp out/gen_2048_r.txt out/ov8_2048.txt
for f in out/ids.txt out/ids_1024.txt out/ids_2048.txt; do python run.py ttft --ids $f --int8 --vary --n 8 2>&1 | grep TTFT | grep -v warm-up | tail -1; done
for f in out/ids.txt out/ids_1024.txt out/ids_2048.txt; do echo "$f megakernel: $(MK_PF_BENCH=1 ./bonsai $G $f 2 2>&1 >/dev/null | grep -oE 'best [0-9.]+ ms')"; done
