#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
output=$(mktemp -d)
device=${OCLOC_DEVICE:-xe3p}
echo "Xe3P offline ISA: $output"
base='-cl-std=CL3.0 -I../common -DTERNOCL_SELECT_KERNELS -DTERNOCL_KERNEL_INT2_INT8_GEMV -DQMODE=0 -DFP8S -DNSG_N=2 -DLS=4'
for mode in INT2_VIA_S8 INT2_VIA_SHFL; do
  for unroll in 1 2 4; do
    dir="$output/$mode-$unroll"
    mkdir "$dir"
    IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir="$dir/" ocloc compile -device "$device" -file int2_int8_dpas.cl \
      -options "$base -D$mode -DU=$unroll" -out_dir "$dir"
    awk -v mode="$mode" -v unroll="$unroll" '
      /\.thread_config/ {config=$0}
      /spilled/ {spills++}
      /shfl\.idx4 / {shuffles++}
      /dpas\./ {
        if (!match($0, /r[0-9]+:b[[:space:]]+r[0-9.]+:b/)) {other++; next}
        reg = substr($0, RSTART+1, RLENGTH-1) + 0
        slot = signed8 % 4
        if (mode == "INT2_VIA_SHFL") {
          if (slot < 2) bank[slot] = reg
          if (slot == 1 && (reg-bank[0])^2 < 64) bad++
          if (slot >= 2 && reg != bank[slot-2]) bad++
        }
        signed8++
      }
      END {
        printf "%s U=%d %s S8xS8=%d other=%d shfl=%d spill_markers=%d\n", mode, unroll, config, signed8, other, shuffles, spills
        if (!signed8 || signed8 % 4 || other || bad || shuffles != (mode == "INT2_VIA_SHFL" ? 8 * signed8 : 0)) exit 1
      }' "$dir"/*_entry_*.asm
  done
done

for tile in 16:64 32:32 64:16; do
  rows=${tile%:*}
  cols=${tile#*:}
  dir="$output/gemm-$rows-$cols"
  mkdir "$dir"
  opts="-cl-std=CL3.0 -I../common -I. -DTERNOCL_SELECT_KERNELS -DQMODE=0 -DINT2_VIA_SHFL -cl-intel-256-GRF-per-thread"
  opts+=" -DMT_M=$rows -DMT_N=$cols -DWG_M=4 -DWG_N=2"
  for kernel in INT2_INT8_GEMM_MT INT2_MOE_GEMM_MT_I8; do
    target="$dir/$kernel"
    mkdir "$target"
    IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir="$target/" ocloc compile -device "$device" \
      -file ../int2_moe/int2_moe_prefill_int8.cl -options "$opts -DTERNOCL_KERNEL_$kernel" -out_dir "$target"
    awk -v kernel="$kernel" -v rows="$rows" -v cols="$cols" '
      /shfl\.idx4 / {shuffles++}
      /dpas\.8x8 .*:b[[:space:]]+r[0-9.]+:b/ {dpas++}
      /spilled/ {spills++}
      END {
        printf "%s %dx%d shfl=%d DPAS=%d spill_markers=%d\n", kernel, rows, cols, shuffles, dpas, spills
        if (spills || shuffles != 32 * cols / 16 || dpas != 4 * (cols / 16) * (rows / 8)) exit 1
      }' "$target"/*_entry_*.asm
  done
done

for width in 32 64; do
  dir="$output/bitcos-$width"
  mkdir "$dir"
  opts='-cl-std=CL3.0 -I. -I../common -I../int2_moe -DFP8S -DQMODE=0 -DWRITE_Q -DSIGN_IL -DY16 -DINT2_VIA_SHFL'
  opts+=" -DTOPK=8 -DNUM_EXPERTS=288 -DMT_M=16 -DMT_N=$width -DWG_M=4 -DWG_N=2 -cl-intel-256-GRF-per-thread"
  IGC_ShaderDumpEnable=1 IGC_DumpToCustomDir="$dir/" ocloc compile -device "$device" \
    -file ../fp8s_moe/bitcos_i8_moe_wg.cl -options "$opts" -out_dir "$dir"
  if [[ $width == 32 ]]; then kernels=(bitcos_i8_moe_gate_up_wg); else kernels=(bitcos_i8_moe_down_combine_wg bitcos_i8_moe_down_y_wg); fi
  for kernel in "${kernels[@]}"; do
    visa=$(grep -l "^\.kernel \"$kernel\"" "$dir"/*_entry_*[0-9].visaasm)
    awk -v kernel="$kernel" '
      /^  - name:/ {active = ($3 == kernel); found += active}
      active && /slm_size:|barrier_count:|private_size:|spill_mem_size:/ && $2 != 0 {print; bad++}
      END {if (!found || bad) exit 1}' "$dir"/*.zeinfo
    awk -v kernel="$kernel" '
      /shfl\.idx4 / {shuffles++}
      /dpas\.8x8 .*:b[[:space:]]+r[0-9.]+:b/ {dpas++}
      /\.slm|sync\.bar|send\.gtwy|spilled/ {bad++}
      END {
        printf "%s shfl=%d DPAS=%d SLM/barrier/spill markers=%d\n", kernel, shuffles, dpas, bad
        if (shuffles != 128 || dpas != 32 || bad) exit 1
      }' "${visa%.visaasm}.asm"
  done
done