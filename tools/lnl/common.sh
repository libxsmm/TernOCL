# Sourced by the Lunar Lake (Arc 140V) job scripts: env, pinning, roofline helpers.
TOP=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
unset LD_LIBRARY_PATH PYTHONPATH IGC_ShaderDumpEnable IGC_DumpToCustomDir
source /swtools/intel-gpu/latest/intel_gpu_vars.sh >/dev/null 2>&1
source /swtools/intel/2026.0/oneapi-vars.sh --force >/dev/null 2>&1
export ZE_AFFINITY_MASK=0
PIN=${PIN:-"taskset -c 4"}   # host thread on E-core 4
PACE=${PACE:-12}             # idle seconds before each re-measure (PL1 recovers)
SPEC_GBS=136.5               # LPDDR5X-8533 x 128 bit
ROOF_GBS=${ROOF_GBS:-107.4}  # measured read roofline (bw_probe, ~100 GiB/s); refreshed by roof()

med() { printf "%s\n" "$@" | sort -g | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}'; }
# roof: run the read probe and set ROOF_GBS to its median over 32 MiB buffers
roof() {
  local o; o=$($PIN $TOP/tools/lnl/build/bw_probe); echo "$o"
  ROOF_GBS=$(echo "$o" | sed -n 's/.*32 MiB.*(\([0-9.]*\) GB\/s).*/\1/p')
  ROOF_GBS=${ROOF_GBS:-107.4}
  echo "# read roofline: $ROOF_GBS GB/s (spec $SPEC_GBS GB/s)"
}
# bw <bytes> <time_us> -> "GB/s %roof %spec"
bw() { awk -v b=$1 -v t=$2 -v r=$ROOF_GBS -v s=$SPEC_GBS 'BEGIN{g=b/(t*1e3); printf "%.1f GB/s %.0f%%roof %.0f%%spec", g, 100*g/r, 100*g/s}'; }
# gib2gb <GiB/s> -> "GB/s %roof %spec"
gib2gb() { awk -v x=$1 -v r=$ROOF_GBS -v s=$SPEC_GBS 'BEGIN{g=x*1.073741824; printf "%.1f GB/s %.0f%%roof %.0f%%spec", g, 100*g/r, 100*g/s}'; }
