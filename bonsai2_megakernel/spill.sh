#!/bin/bash
# offline compile of the decode megakernel for BMG (B70) with ocloc: reports spills / errors and the binary size
#   ./spill.sh bonsai_body.cl            SOPTS=-DDEC_LONG ./spill.sh bonsai_body.cl   (long-context token kernel)
MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}
T=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
GPU_VARS=${GPU_VARS:-/swtools/intel-gpu/latest/intel_gpu_vars.sh}
[[ -f $GPU_VARS ]] && source "$GPU_VARS" >/dev/null 2>&1
cd "$MK_DIR"
for b in "$@"; do
  cat bonsai_head.cl $b > /tmp/sp_$$.cl
  ocloc compile -file /tmp/sp_$$.cl -device bmg -options "-cl-std=CL3.0 -I$T -I$T/../common -I$MK_DIR -DWG=1024 $SOPTS" -output /tmp/sp_$$ -output_no_suffix > /tmp/sp_$$.log 2>&1
  echo "$b$SOPTS: $(grep -iE 'spill|error' /tmp/sp_$$.log | head -3 | tr '\n' ' ') $(ls -la /tmp/sp_$$.bin 2>/dev/null | awk '{print $5}') bytes"
done
rm -f /tmp/sp_$$*
