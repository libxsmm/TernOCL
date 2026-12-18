#!/bin/bash
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
ARGS=("$@"); set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null; set -- "${ARGS[@]}"
export MK_DIR=${MK_DIR:-$(cd "$(dirname "$0")" && pwd)}; export TERNOCL=${TERNOCL:-$MK_DIR/../int2_fp16_upcvt}
cd $MK_DIR
echo 9 > out/one.txt
for v in ${VS:-a b}; do
  cat bonsai_head.cl bonsai_bisect_$v.cl > bonsai.cl
  MK_LAYERS=1 MK_DUMP_OG=out/og_$v.bin ./bonsai $W/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf out/one.txt 1 >/dev/null 2>&1
done
python - <<'PY'
import numpy as np
a=np.fromfile('out/og_a.bin',np.float32); b=np.fromfile('out/og_b.bin',np.float32)
print('ab diff', np.abs(a[6144:]-b[6144:]).max(), 'og diff', np.abs(a[:6144]-b[:6144]).max(), 'og scale', np.abs(a[:6144]).max())
d=np.abs(a[:6144]-b[:6144]).reshape(48,2,64).max(axis=2); print(np.argwhere(d>1e-4*np.abs(a).max())[:20].tolist())
PY
