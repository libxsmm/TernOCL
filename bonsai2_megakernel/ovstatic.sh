#!/bin/bash
# OV GenAI decode on the B70: wall vs GPU-busy per token (headroom for a static/replayed decode graph), plus
# the queue / record-replay knobs this OCL build accepts
W=${WORK:-/data/nfs_home/egeorgan/bonsai2_b70}
set --; source ${GENAI_SH:-$W/genai.sh} >/dev/null
source /swtools/intel-gpu/latest/intel_gpu_vars.sh >/dev/null 2>&1
cd $W/mk; mkdir -p out/ovs; rm -rf out/ovs/*
cat > out/ovs/dec.py <<'EOF'
import openvino_genai as og, time, sys
n = int(sys.argv[1])
pipe = og.LLMPipeline("/data/nfs_home/egeorgan/bonsai2_b70/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf", "GPU", GGUF_READER="FRONTEND")
cfg = og.GenerationConfig(max_new_tokens=n, ignore_eos=True, do_sample=False)
p = "Explain photosynthesis in two sentences."
pipe.generate(p, cfg)
for i in range(2):
    r = pipe.generate(p, cfg)
    pm = r.perf_metrics
    print(f"TTFT {pm.get_ttft().mean:.1f} ms, TPOT {pm.get_tpot().mean:.2f} ms = {1000 / pm.get_tpot().mean:.1f} tok/s", flush=True)
EOF
echo "== baseline"; python out/ovs/dec.py 256 2>&1 | grep TPOT
echo "== OV_GPU_QUEUE_TYPE=in_order"; OV_GPU_QUEUE_TYPE=in_order python out/ovs/dec.py 256 2>&1 | grep -E "TPOT|rror"
echo "== OV_GPU_RECORD_REPLAY=1"; OV_GPU_RECORD_REPLAY=1 python out/ovs/dec.py 256 2>&1 | grep -E "TPOT|rror"
echo "== unitrace (3 x 256-token generates)"
unitrace --opencl --device-timing -o out/ovs/ut python out/ovs/dec.py 256 > /dev/null 2>&1
f=$(ls out/ovs/ut* | head -1); awk '/Device Timing Summary/{f=1} f' $f | grep -E "Total Device" | head -2
awk '/Device Timing Summary/{f=1} f' $f | sed 's/  */ /g' | awk -F, 'NR>3 && NF>4 {c+=$2} END {print "kernel launches", c}'
