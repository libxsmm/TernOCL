#!/bin/bash
# bench2.sh "<env assignments>|<MK_OPTS>" ... : decode throughput for engine configs (current bonsai_body.cl)
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source $W/genai.sh >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$W/mk} TERNOCL=${TERNOCL:-$W/openvino/src/plugins/intel_gpu/thirdparty/TernOCL/int2_fp16_upcvt}
cd $MK_DIR
cat bonsai_head.cl ${BODY:-bonsai_body.cl} > bonsai.cl
for c in "$@"; do
  envs="${c%%|*}"; opts="${c#*|}"
  out=$(env $envs MK_OPTS="$opts" ./bonsai $W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf out/ids.txt ${N:-64} 2>&1 >out/bench_gen.txt | grep -E "decode|rror|failed|spill" | tr '\n' ' ')
  echo "[$c] $out $(python run.py cmp out/bench_gen.txt out/ref_64.txt)"
done
