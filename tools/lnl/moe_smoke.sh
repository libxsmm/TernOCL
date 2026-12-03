#!/bin/bash
#SBATCH -p lnl -N1 -t 30 -J moe_smoke
# One correctness + timing run of every MoE decode driver (default tiles).
source ${TERNOCL:-/data/nfs_home/egeorgan/ternocl_tune_moe/TernOCL}/tools/lnl/common.sh
T=${T:-1}
r() { (cd $TOP/$1/build && $PIN ./$2 --t $T --dir . --sets 24 --iters 10 "${@:3}" 2>&1 | grep -E "check|bits|gate_up .* us|FAIL|rror" ); sleep 5; }
r int2_moe int2_moe_ocl --gu 1,1,1 --dn 1,1,1
r int2_moe int2_moe_ocl --int8 --gu 1,1,1 --dn 1,1,1
r int2_moe int2_moe_ocl --int8 --gu 2,2,2 --dn 1,3,1 --fused
r bitcos_moe bitcos_moe_ocl --z 0.40 --gu 1,1,1 --dn 1,1,1
r bitcos_moe bitcos_moe_ocl --z 0.40 --gu 2,2,2 --dn 1,3,1
r bitcos_moe bitcos_moe_ocl --z 0.40 --gu 1,4,1 --dn 2,6,1 --fused
r int1_fp16_moe int1_moe_ocl --gu 1,1,1 --dn 1,1,1
r int1_fp16_moe int1_moe_ocl --gu 2,2,2 --dn 1,3,1 --fused
p() { (cd $TOP/$1/build && $PIN ./$2 --t 1024 --dir . --sets 4 --iters 3 --check 2 "${@:3}" 2>&1 | grep -E "check|layer|FAIL|rror" ); sleep 5; }
p int2_moe int2_moe_prefill_ocl --tile 32,32,2,4
p int2_moe int2_moe_prefill_ocl --int8 0 --tile 8,128,4,2
p int1_fp16_moe int1_moe_prefill_ocl --tile 32,32,2,4
p bitcos_moe bitcos_moe_prefill_ocl --z 0.40 --tile 32,16,1,4
p bitcos_moe bitcos_moe_prefill_ocl --z 0.40 --tile 64,32,2,2
