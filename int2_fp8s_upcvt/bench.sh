#!/bin/bash
# int2 GEMV, FP16 scales (int2_fp16_upcvt) vs E4M3 scales (int2_fp8s_upcvt), same tiles, alternating
# REPS times with PACE s idle before each run (BKM), median.  bash bench.sh <out.txt>
TOP=$(cd "$(dirname "$0")/.." && pwd); OUT=${1:-/dev/stdout}
unset IGC_ShaderDumpEnable IGC_DumpToCustomDir
PIN=${PIN:-"taskset -c 4"}; PACE=${PACE:-12}; IT=${IT:-50}; REPS=${REPS:-3}
SHAPES=${SHAPES:-"8B.qkv:4096:6144 8B.o_proj:4096:4096 8B.gate_up:4096:24576 8B.down:12288:4096 8B.lm_head:4096:151680 27B.gate_up:5120:34816 27B.down:17408:5120 27B.qkvz:5120:16384 27B.out_proj:6144:5120 27B.qkv:5120:14336 27B.lm_head:5120:248320"}
dt() { grep -a "Avg dev   time" | sed 's/.*: \([0-9.]*\) ms.*/\1/'; }
med() { printf "%s\n" "$@" | sort -g | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}'; }
run() { (cd $TOP/$1/build && $PIN ./$1_ocl --m 1 --k $K --n $N ${TILE:-} --iters $IT --no-validate) | dt; }
for sh in $SHAPES; do IFS=: read name K N <<<"$sh"
  a=(); b=()
  for r in $(seq $REPS); do
    sleep $PACE; a+=($(run int2_fp16_upcvt))
    sleep $PACE; b+=($(run int2_fp8s_upcvt))
  done
  ta=$(med "${a[@]}"); tb=$(med "${b[@]}")
  printf "%-13s K=%-5s N=%-6s | fp16 scales %8s ms | e4m3 scales %8s ms | x%.3f | reps %s / %s\n" \
    $name $K $N $ta $tb $(awk "BEGIN{print $ta/$tb}") "${a[*]}" "${b[*]}" | tee -a $OUT
done
