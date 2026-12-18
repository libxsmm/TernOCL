#!/bin/bash
# SFC GEMM order default: per-phase GEMM time at 2048 (row-major vs SFC), then the full comparison vs OV at 1K..8K
cd $(dirname "$0")
NS=" " TSN=2048 ./sfc.sh
NS="1024 2048 4096 8192" ./allp.sh
