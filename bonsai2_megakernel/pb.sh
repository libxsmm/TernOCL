#!/bin/bash
source /swtools/intel-gpu/latest/intel_gpu_vars.sh
export ZE_AFFINITY_MASK=0 MK_DIR=/data/nfs_home/egeorgan/bonsai2_b70/mk TERNOCL=/data/nfs_home/egeorgan/bonsai2_b70/openvino/src/plugins/intel_gpu/thirdparty/TernOCL/int2_fp16_upcvt
cd $MK_DIR; ./pbench
