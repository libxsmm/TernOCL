#!/bin/bash
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
source /swtools/intel-gpu/latest/intel_gpu_vars.sh
T=$W/openvino/src/plugins/intel_gpu/thirdparty/TernOCL/int2_fp16_upcvt
cd $W/mk
for b in "$@"; do
  cat bonsai_head.cl $b > /tmp/sp_$$.cl
  ocloc compile -file /tmp/sp_$$.cl -device bmg -options "-cl-std=CL3.0 -I$T -I$T/../common -I$W/mk -DWG=1024 $SOPTS" -output /tmp/sp_$$ -output_no_suffix > /tmp/sp_$$.log 2>&1
  echo "$b: $(grep -iE 'spill|error' /tmp/sp_$$.log | head -3 | tr '\n' ' ') $(ls -la /tmp/sp_$$.bin 2>/dev/null | awk '{print $5}')"
done
