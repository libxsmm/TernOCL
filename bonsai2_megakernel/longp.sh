#!/bin/bash
# long prompts (1024 / 2048 tokens): prefill megakernel vs kernel train vs OV int8 prefill; TTFT + 32 greedy tokens
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
echo "=== 60-token prompt (256 tokens vs OV reference)"
MK_PF_BENCH=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep pfbench
MK_PF_MK=0 MK_PF_BENCH=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep pfbench
MK_PF_FATTN_SHORT=1 MK_PF_BENCH=1 ./bonsai $G out/ids.txt 2 2>&1 >/dev/null | grep pfbench | sed "s/^/DPAS attention: /"
./bonsai $G out/ids.txt 256 2>&1 >out/gen_256.txt | grep prompt; python run.py cmp out/gen_256.txt out/ref_256.txt
for n in 1024 2048; do
    echo "=== $n-token prompt"
    for mk in 1 0; do
        name=$([[ $mk == 1 ]] && echo megakernel || echo kernel-train)
        MK_PF_MK=$mk MK_PF_BENCH=1 ./bonsai $G out/ids_$n.txt 2 2>&1 >/dev/null | grep pfbench
        for r in 1 2; do MK_PF_MK=$mk ./bonsai $G out/ids_$n.txt 32 2>&1 >out/gen_${n}_$mk.txt | grep prompt | sed "s/^/$name: /"; done
    done
    python run.py ttft --ids out/ids_$n.txt --int8 --vary --n 32 --out out/ov8_$n.txt 2>&1 | grep -E "TTFT"
    echo -n "megakernel vs OV int8: "; python run.py cmp out/gen_${n}_1.txt out/ov8_$n.txt
    echo -n "kernel-train vs OV int8: "; python run.py cmp out/gen_${n}_0.txt out/ov8_$n.txt
    echo -n "megakernel vs kernel-train: "; python run.py cmp out/gen_${n}_1.txt out/gen_${n}_0.txt
done
MK_PF_TS=1 ./bonsai $G out/ids_2048.txt 2 2>&1 >/dev/null | grep pfts
