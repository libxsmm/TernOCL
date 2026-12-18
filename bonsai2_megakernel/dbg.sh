#!/bin/bash
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source $W/genai.sh >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$W/mk} TERNOCL=${TERNOCL:-$W/openvino/src/plugins/intel_gpu/thirdparty/TernOCL/int2_fp16_upcvt}
cd $MK_DIR
MK_OPTS="$1" ./bonsai $W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf out/ids.txt ${N:-16} 2>&1 | grep -v loaded | tail -${TAILN:-25}
