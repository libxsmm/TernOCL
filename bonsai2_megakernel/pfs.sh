#!/bin/bash
# pfs.sh "ENV=.. ENV=.." ... : prefill time + pf_gemm device time per config
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR; cat bonsai_head.cl bonsai_body.cl > bonsai.cl
for c in "$@"; do
  rm -rf out/ut; mkdir -p out/ut
  env $c unitrace --opencl --device-timing -o out/ut/u ./bonsai $W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf out/ids.txt 2 > out/pfs_gen.txt 2> out/ut/stderr.txt
  f=$(ls out/ut/u* | head -1)
  echo "[$c] $(grep -o 'prompt.*ms/tok)' out/ut/stderr.txt) $(awk '/Device Timing Summary/{f=1} f' $f | grep -E ' pf_gemm| pf_reduce' | sed 's/  */ /g' | cut -d, -f1,3 | tr '\n' ' ')"
done
