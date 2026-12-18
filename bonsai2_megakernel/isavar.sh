#!/bin/bash
# compile prefill_mk with vISA option variants; report the GEMM tile loops' sync counts (ISA dump)
source /swtools/intel-gpu/latest/intel_gpu_vars.sh >/dev/null 2>&1
cd /data/nfs_home/egeorgan/bonsai2_b70/mk
T=/data/nfs_home/egeorgan/bonsai2_b70/openvino/src/plugins/intel_gpu/thirdparty/TernOCL/int2_fp16_upcvt
O="-cl-std=CL3.0 -cl-fp32-correctly-rounded-divide-sqrt -cl-intel-256-GRF-per-thread -I$T -I$T/../common -I$PWD -DWG=512 -DPM_CFGS=82 -DPM_SK=0 $EXTRA"
for v in "$@"; do
    d=/tmp/isa_t; rm -rf $d
    if [[ $v == none ]]; then io=""; else io="-igc_opts 'VISAOptions=$v'"; fi
    eval IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir=$d ocloc compile -file prefill_mk.cl -device bmg -options \"$O $io\" -output /tmp/pm -output_no_suffix 2>&1 | grep -E "error" | head -2
    f=$(grep -l "//.kernel prefill_mk" $d/*.asm 2>/dev/null | head -1)
    [[ -z $f ]] && { echo "== $v: no asm"; continue; }
    echo "== $v: $(grep -m1 instCount $f) $(grep -m1 'spill size' $f)"
    python3 /tmp/bbstat.py $f | sed -n 3,5p
done
