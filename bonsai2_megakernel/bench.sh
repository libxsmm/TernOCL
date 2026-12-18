#!/bin/bash
# bench.sh body.cl [N]: decode throughput of a kernel body variant (no TS), 3 repeats
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source $W/genai.sh >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$W/mk} TERNOCL=${TERNOCL:-$W/openvino/src/plugins/intel_gpu/thirdparty/TernOCL/int2_fp16_upcvt}
cd $MK_DIR
for b in "$@"; do
  cat bonsai_head.cl $b > bonsai.cl
  for r in 1 2; do
    MK_OPTS="$VOPTS" ./bonsai $W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf out/ids.txt ${N:-128} 2>&1 >out/bench_gen.txt | grep decode | sed "s|^|$b: |"
  done
  python run.py cmp out/bench_gen.txt out/ref_64.txt
done
