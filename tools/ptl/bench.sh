#!/bin/bash
# One pinned BKM measurement on the Panther Lake iGPU: tools/ptl/bench.sh <variant dir> <M> <K> <N> [driver args...]
#   - host thread on E-core 4, PACE s idle before the run (default 10), driver warm-up >= 1 s over rotating sets;
#   - time = the driver's last "Avg dev time|gemm" line (activation-quantization / decode kernels included);
#   - GiB/s = the first figure on that line (actual bytes; BITCOS drivers also print an int2-equivalent figure);
#   - prints % of the read roofline (ROOF, GiB/s, from tools/lnl/build/bw_probe) for M <= 8, else TFLOPS.
# Build the variant first (make -C <variant> CXX=g++); add --sets 12 for GEMMs (rotating A/B/C).
ROOF=${ROOF:-74.1}
TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
d=$1 m=$2 k=$3 n=$4; shift 4
bin=$(ls $TOP/$d/build | grep '_ocl$' | head -1)
sleep ${PACE:-10}
L=$(cd $TOP/$d/build && taskset -c 4 ./$bin --m $m --k $k --n $n --no-validate "$@" 2>&1 | grep -aE 'Avg dev +(time|gemm) *:' | tail -1)
t=$(echo "$L" | grep -aoE '(time|gemm) *: [0-9.]+' | grep -oE '[0-9.]+$')
g=$(echo "$L" | grep -aoE '[0-9.]+ GiB/s' | head -1 | awk '{print $1}')
awk -v d="$d $*" -v m=$m -v k=$k -v n=$n -v t=$t -v g=$g -v r=$ROOF 'BEGIN{
  if (m <= 8) printf "%-62s M=%-4d K=%-5d N=%-6d %8.4f ms %6.1f GiB/s %4.0f%% roof\n", d, m, k, n, t, g, 100 * g / r;
  else        printf "%-62s M=%-4d K=%-5d N=%-6d %8.4f ms %6.1f TFLOPS\n", d, m, k, n, t, 2 * m * k * n / (t * 1e9) }'
