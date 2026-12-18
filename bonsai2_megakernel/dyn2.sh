#!/bin/bash
# dynamic GEMM queue at 1024 / 4096, then the full 8192 comparison vs OV int8 (prefill, TTFT, 128 tokens)
cd /data/nfs_home/egeorgan/bonsai2_b70/mk
NS="1024 4096" ./dyn.sh
NS=8192 ./allp.sh
