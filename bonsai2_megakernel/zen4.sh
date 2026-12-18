#!/bin/bash
# full prefill comparison on one node: megakernel / kernel train (fused residual vs pf_reduce) / OV int8, 60 / 1024 / 2048
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
hostname; clinfo -l 2>/dev/null | grep -i device | head -2
for f in out/ids.txt out/ids_1024.txt out/ids_2048.txt; do
    echo "=== $f"
    echo "megakernel:          $(MK_PF_MK=1 MK_PF_BENCH=1 ./bonsai $G $f 2 2>&1 >/dev/null | grep -oE 'best [0-9.]+ ms|error.*')"
    echo "train fused resid:   $(MK_PF_MK=0 MK_PF_BENCH=1 ./bonsai $G $f 2 2>&1 >/dev/null | grep -oE 'best [0-9.]+ ms|error.*')"
    echo "train pf_reduce:     $(MK_PF_MK=0 MK_PF_REDUCE=1 MK_PF_BENCH=1 ./bonsai $G $f 2 2>&1 >/dev/null | grep -oE 'best [0-9.]+ ms|error.*')"
    python run.py ttft --ids $f --int8 --vary --n 8 2>&1 | grep TTFT | grep -v warm-up | tail -1
done
MK_PF_MK=0 ./bonsai $G out/ids.txt 256 2>&1 >out/gen_256.txt | grep prompt; python run.py cmp out/gen_256.txt out/ref_256.txt
./bonsai $G out/ids.txt 256 2>&1 >out/gen_256.txt | grep prompt; python run.py cmp out/gen_256.txt out/ref_256.txt
for n in 1024 2048; do for mk in 1 0; do MK_PF_MK=$mk ./bonsai $G out/ids_$n.txt 32 2>&1 >out/gen_z.txt | grep prompt; python run.py cmp out/gen_z.txt out/ov8_$n.txt; done; done
