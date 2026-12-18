#!/bin/bash
# Megakernel end-to-end test on the B70: tokenize, OV reference (once), engine, compare.
set -o pipefail
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
source $W/genai.sh >/dev/null
export MK_DIR=${MK_DIR:-$W/mk}
export TERNOCL=${TERNOCL:-$W/openvino/src/plugins/intel_gpu/thirdparty/TernOCL/int2_fp16_upcvt}
cd $MK_DIR
N=${N:-64}
mkdir -p out
[[ -s out/ids.txt ]] || python run.py ids --out out/ids.txt
[[ -s out/ref_$N.txt || -n "$NOREF" ]] || python run.py ref --ids out/ids.txt --n $N --out out/ref_$N.txt
./bonsai $W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf out/ids.txt $N > out/gen.txt || exit 1
python run.py text --ids out/gen.txt
[[ -s out/ref_$N.txt ]] && python run.py cmp out/gen.txt out/ref_$N.txt
