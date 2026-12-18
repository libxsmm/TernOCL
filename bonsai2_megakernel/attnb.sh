#!/bin/bash
# attention-only benchmark: variants of fattn.clh given as files (copied in turn), 2048 and 1024 tokens
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source $W/genai.sh >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$W/mk} TERNOCL=${TERNOCL:-$W/openvino/src/plugins/intel_gpu/thirdparty/TernOCL/int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
G=$W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf
cp fattn.clh /tmp/fattn_cur.clh
for v in "$@"; do
    cp $v fattn.clh
    for n in 2048 1024; do echo "$v: $(MK_PF_MK=0 MK_PF_ATTNBENCH=1 ./bonsai $G out/ids_$n.txt 2 2>&1 >/dev/null | grep attnbench)"; done
done
cp /tmp/fattn_cur.clh fattn.clh
