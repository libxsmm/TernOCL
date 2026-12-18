#!/bin/bash
# OV int8 TernOCL prefill: TTFT on the 60-token prompt, tokens vs fp16 reference, prefill kernel breakdown
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null
cd $W/mk
python run.py ttft --ids out/ids.txt --n 64 --int8 --out out/ov_int8_64.txt 2>&1 | grep -E "OV|rror"
echo "OV int8 vs ref: $(python run.py cmp out/ov_int8_64.txt out/ref_64.txt)"
rm -rf out/ovut8; mkdir -p out/ovut8
OV_GPU_TERNOCL_INT2_INT8_PREFILL=1 unitrace --opencl --device-timing -o out/ovut8/u python run.py ttft --ids out/ids.txt --n 1 --int8 > /dev/null 2>&1
f=$(ls out/ovut8/u* | head -1)
awk '/Device Timing Summary/{f=1} f' $f | sed 's/  */ /g' | cut -d, -f1-3 | sed -n 7,30p
