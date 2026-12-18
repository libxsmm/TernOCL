#!/bin/bash
# OV TTFT on the same 60-token prompt, fp16 and int8 TernOCL prefill; int8 tokens vs fp16 reference
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null
cd $W/mk
python run.py ttft --ids out/ids.txt --n 64 --out out/ov_fp16_64.txt 2>&1 | grep -E "OV|rror"
python run.py ttft --ids out/ids.txt --n 64 --int8 --out out/ov_int8_64.txt 2>&1 | grep -E "OV|rror"
echo "OV fp16 vs ref: $(python run.py cmp out/ov_fp16_64.txt out/ref_64.txt)"
echo "OV int8 vs ref: $(python run.py cmp out/ov_int8_64.txt out/ref_64.txt)"
# OV prefill kernel breakdown: 5 prefills (warm-up + 4) of the 60-token prompt, 1 new token each
rm -rf out/ovut; mkdir -p out/ovut
unitrace --opencl --device-timing -o out/ovut/u python run.py ttft --ids out/ids.txt --n 1 > /dev/null 2>&1
f=$(ls out/ovut/u* | head -1)
awk '/Device Timing Summary/{f=1} f' $f | sed 's/  */ /g' | cut -d, -f1-3 | head -45
