#!/bin/bash
# Run a megakernel tool on the B70 node: run_b70.sh <binary> [args...]
source /swtools/intel-gpu/latest/intel_gpu_vars.sh
export ZE_AFFINITY_MASK=0
export MK_DIR=/data/nfs_home/egeorgan/bonsai2_b70/mk
export TERNOCL=/data/nfs_home/egeorgan/bonsai2_b70/openvino/src/plugins/intel_gpu/thirdparty/TernOCL/int2_fp16_upcvt
cd $MK_DIR
"$@"
