#!/bin/bash
#SBATCH -J ov-bonsai2-build
#SBATCH -p bmtxb70
#SBATCH -w pcl-kini04
#SBATCH -N 1
#SBATCH --exclusive
#SBATCH -t 04:00:00
#SBATCH -o /data/nfs_home/egeorgan/bonsai2_b70/logs/%x-%j.out
# OpenVINO (master, TernOCL submodule) + GenAI + tokenizers build, per the Bonsai 2 guide
# (src/plugins/intel_gpu/docs/ternocl_int2_bonsai2_from_scratch.md, step 2), GCC.
set -euo pipefail
source /data/nfs_home/egeorgan/bonsai2_b70/env.sh
export PATH=/data/nfs_home/egeorgan/bitnet/BitNet/miniforge3/bin:$PATH   # cmake 4.x, ninja
cd $OV_ROOT
gcc --version | head -1; cmake --version | head -1; nproc
cmake -B build -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/gcc -DCMAKE_CXX_COMPILER=/usr/bin/g++ \
  -DCMAKE_INSTALL_PREFIX=$OV_ROOT/install \
  -DOPENVINO_EXTRA_MODULES=$WORK/openvino.genai \
  -DENABLE_PYTHON=ON -DPython3_EXECUTABLE=$WORK/bench-venv/bin/python \
  -DGPU_RT_TYPE=OCL -DENABLE_SYSTEM_OPENCL=OFF \
  -DENABLE_INTEL_CPU=ON -DENABLE_INTEL_NPU=OFF \
  -DENABLE_SAMPLES=OFF -DENABLE_TESTS=OFF \
  -DENABLE_OV_ONNX_FRONTEND=OFF -DENABLE_OV_PADDLE_FRONTEND=OFF -DENABLE_OV_PYTORCH_FRONTEND=OFF \
  -DENABLE_OV_TF_FRONTEND=OFF -DENABLE_OV_TF_LITE_FRONTEND=OFF -DENABLE_OV_JAX_FRONTEND=OFF \
  -DCMAKE_POLICY_VERSION_MINIMUM=3.5
cmake --build build -j 200 && cmake --install build
echo BUILD-OK
