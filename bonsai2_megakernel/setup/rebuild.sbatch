#!/bin/bash
#SBATCH -p bmtxb70
#SBATCH -t 120
#SBATCH -o /data/nfs_home/egeorgan/bonsai2_b70/logs/rebuild-%j.log
set -euo pipefail
source /data/nfs_home/egeorgan/bonsai2_b70/env.sh
export PATH=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin:$PATH
cd $OV_ROOT
cmake --build build -j 200 && cmake --install build > /dev/null
echo BUILD-OK
