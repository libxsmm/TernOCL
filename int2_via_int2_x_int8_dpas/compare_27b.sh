#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
unset IGC_ShaderDumpEnable IGC_DumpToCustomDir ONEDNN_VERBOSE
driver=./build/compare_27b
modes=(lut onednn)
if [[ ${LEVEL_ZERO:-0} == 1 ]]; then
    driver=./build/compare_l0
    modes=(lut level_zero)
fi
for shape in gate_up:5120:34816 down:17408:5120 qkvz:5120:16384 out_proj:6144:5120 qkv:5120:14336 lm_head:5120:248320; do
    IFS=: read -r name depth columns <<< "$shape"
    if (( $# )) && [[ " $* " != *" $name "* ]]; then continue; fi
    sets=12
    if [[ $name == lm_head ]]; then sets=4; fi
    for mode in "${modes[@]}"; do
        args=(--m 1024 --k "$depth" --n "$columns" --qmode 0 --mt-m 32 --mt-n 32)
        if [[ $mode != onednn ]]; then
            flags='-DINT2_VIA_SHFL -DINT2_PAIR_K -DINT2_LONG_K -DPF=1 -DINT2_PIPE_SCALE'
            case $name in
                down) args+=(--wg-m 4 --wg-n 2); flags+=' -DPFA=1' ;;
                out_proj|qkv) args+=(--wg-m 2 --wg-n 2) ;;
                *) args+=(--wg-m 8 --wg-n 1) ;;
            esac
            args+=(--opts "$flags")
            if [[ $mode == level_zero ]]; then args+=(--level-zero); fi
        else
            args+=(--onednn)
        fi
        echo "$name $mode sets=$sets"
        result=$("$driver" "${args[@]}" --sets 2 --distinct-sets --warm-ms 0 --iters 3)
        if [[ $result != *'2/2 sets PASSED'* ]]; then printf '%s\n' "$result"; exit 1; fi
        taskset -c "${CPU:-4}" "$driver" "${args[@]}" --sets "$sets" --iters 120 --warm-ms 1000 --no-validate |
            grep -aE 'oneDNN:|Avg host  time:|Avg dev   (gemm|time):'
    done
done