#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
driver=./build/int2_int8_dpas_ocl
M=${M:-1024}
case $M in
    1024|2048|4096) ;;
    *) echo "Expected M=1024, 2048 or 4096" >&2; exit 2 ;;
esac
printf 'shape mode mt_m mt_n wg_m wg_n pre_ms gemm_ms gemm_tops total_ms total_tops\n'
for shape in gate_up:5120:34816 down:17408:5120 qkvz:5120:16384 out_proj:6144:5120 qkv:5120:14336 lm_head:5120:248320; do
    IFS=: read -r name depth columns <<< "$shape"
    if (( $# )) && [[ " $* " != *" $name "* ]]; then continue; fi
    sets=12
    if [[ $name == lm_head ]]; then sets=4; fi
    for mode in ${MODES:-int8 fp8 fp16}; do
        args=(--m "$M" --k "$depth" --n "$columns" --qmode 0 --mt-m 32 --mt-n 32)
        flags=''
        case $mode in
            int8) flags='-DINT2_VIA_SHFL -DINT2_PAIR_K -DINT2_LONG_K -DINT2_PIPE_SCALE' ;;
            fp8) args+=(--fp8-a) ;;
            fp16) args+=(--fp16-to-fp8) ;;
            *) echo "Unknown input mode $mode" >&2; exit 2 ;;
        esac
        case $M:$mode:$name in
            2048:int8:gate_up|1024:int8:down) wg=2:4; flags+=' -DPF=1'; args+=(--m-first) ;;
            *:int8:gate_up) wg=8:1; flags+=' -DPF=1' ;;
            *:int8:qkvz) wg=4:1; flags+=' -DPF=0' ;;
            *:int8:down|*:int8:out_proj|*:int8:qkv) wg=2:2; flags+=' -DPF=0' ;;
            1024:int8:lm_head) wg=4:1; flags+=' -DPF=2' ;;
            *:int8:lm_head) wg=4:2; flags+=' -DPF=1' ;;
            2048:fp8:gate_up|2048:fp8:lm_head) wg=2:4; flags='-DPF=1 -DINT2_PIPE_SCALE -DINT2_FP8_SCALE_CVT'; args+=(--m-first) ;;
            *:fp8:gate_up|*:fp8:lm_head) wg=8:1; flags='-DPF=1 -DINT2_PIPE_SCALE -DINT2_FP8_SCALE_CVT' ;;
            4096:fp8:down|4096:fp16:down) wg=2:2; flags='-DPF=0' ;;
            *:fp8:down) wg=2:4; flags='-DPF=1 -DPFA=1 -DINT2_PIPE_SCALE -DINT2_FP8_SCALE_CVT' ;;
            *:fp8:qkvz) wg=4:2; flags='-DPF=2' ;;
            1024:fp8:out_proj) wg=4:2; flags='-DPF=1 -DPFA=1 -DINT2_PIPE_SCALE -DINT2_FP8_SCALE_CVT' ;;
            1024:fp8:qkv) wg=2:4; flags='-DPF=0' ;;
            *:fp8:out_proj|*:fp8:qkv|*:fp16:qkv) wg=2:2; flags='-DPF=0' ;;
            2048:fp16:gate_up|2048:fp16:qkvz) wg=2:4; flags='-DPF=1 -DINT2_PIPE_SCALE'; args+=(--m-first) ;;
            *:fp16:gate_up|*:fp16:lm_head) wg=8:1; flags='-DPF=1 -DINT2_PIPE_SCALE' ;;
            *:fp16:down|2048:fp16:out_proj) wg=1:8; flags='-DPF=1 -DPFA=1 -DINT2_PIPE_SCALE' ;;
            *:fp16:qkvz) wg=4:1; flags='-DPF=0' ;;
            *:fp16:out_proj) wg=2:4; flags='-DPF=0' ;;
        esac
        IFS=: read -r rows cols <<< "$wg"
        args+=(--wg-m "$rows" --wg-n "$cols" --opts "$flags")
        if [[ ${VALIDATE:-1} == 1 ]]; then
            "$driver" "${args[@]}" --sets 1 --warm-ms 0 --iters 2 | grep -a '1/1 sets PASSED' >&2
        fi
        taskset -c "${CPU:-4}" "$driver" "${args[@]}" --sets "$sets" --warm-ms "${WARM_MS:-500}" --iters "${ITERS:-101}" --no-validate |
            awk -v name="$name" -v mode="$mode" -v rows="$rows" -v cols="$cols" '
                /Avg dev +pre/ {pre=$5}
                /Avg dev +gemm/ {gemm=$4; rate=substr($6,2)/1000}
                /Avg dev +time/ {print name,mode,32,32,rows,cols,pre,gemm,rate,$4,substr($6,2)/1000; found=1}
                END {if (!found) exit 1}'
    done
done