#!/bin/bash
# Bonsai 2 27B megakernels on an Intel Arc Pro B70 (Xe2): set everything up from scratch and run, BKMs built in.
#
#   ./setup_and_run.sh [stage ...]      default: all
#
# stages (each one skips work that is already done; rerun any stage on its own):
#   deps    check the tools: git, g++ (C++17, OpenMP), cmake >= 3.26, ninja, python3 >= 3.11, OpenCL ICD, GPU runtime
#   ov      clone + build OpenVINO master and GenAI/tokenizers (TernOCL int2 path, GGUF frontend) into $WORK; needs
#           ~35 GB and ~25 min on a 100+ core node. It's the reference, the tokenizer and the OV baseline.
#   model   download Ternary-Bonsai-2-27B-PQ2_0.gguf (7.2 GB)
#   build   build the megakernel engine (./bonsai) and check that the decode kernel doesn't spill
#   run     60-token chat prompt: prefill megakernel + 256 decode launches, text, OV greedy reference, token compare
#   bench   prefill + 128-token decode at NS prompt lengths (default "60 1024 2048 4096 8192"),
#           megakernel vs OV int8 prefill, timing + tokens
#   all     deps ov model build run
#
# environment (all optional):
#   WORK        top directory for OV, GenAI, the venv, the model and outputs     (default $HOME/bonsai2_mk)
#   GPU_VARS    script that sets up the Intel GPU runtime (compute-runtime / IGC / unitrace)
#               (default /swtools/intel-gpu/latest/intel_gpu_vars.sh when it exists)
#   JOBS        build parallelism (default nproc)
#   NS          prompt lengths for bench
#   ZE_AFFINITY_MASK  which GPU on multi-GPU hosts (default 0)
#
# on the PCL cluster (Slurm partition b70 = pcl-zen4 / pcl-adl01 / pcl-arl01, all Arc Pro B70):
#   ./setup_and_run.sh deps ov model build                           # login node or a big build node (no GPU needed)
#   srun -p b70 -w pcl-zen4 -n1 --exclusive -t 60 ./setup_and_run.sh run bench
set -eo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
export WORK=${WORK:-$HOME/bonsai2_mk}
export OV_ROOT=$WORK/openvino
export ZE_AFFINITY_MASK=${ZE_AFFINITY_MASK:-0}
export MK_DIR=$HERE
export TERNOCL=${TERNOCL:-$HERE/../int2_fp16_upcvt}  # this TernOCL checkout's kernels (int2_fp16_upcvt, int2_via_int2_x_int8_dpas, common)
export BONSAI_GGUF=${BONSAI_GGUF:-$WORK/bonsai2-gguf/Ternary-Bonsai-2-27B-PQ2_0.gguf}
JOBS=${JOBS:-$(nproc)}
GPU_VARS=${GPU_VARS:-/swtools/intel-gpu/latest/intel_gpu_vars.sh}
OUT=$WORK/out
mkdir -p "$WORK" "$OUT"

log() { echo -e "\n=== $*" >&2; }
die() { echo "ERROR: $*" >&2; exit 1; }

# BKM: the GPU runtime vars must be sourced or OpenCL finds no GPU; OV's setupvars.sh parses "$@", so clear it first
gpu_env() {
    if [[ -f $GPU_VARS ]]; then
        set --
        source "$GPU_VARS" >/dev/null 2>&1 || true
    fi
}
ov_env() {
    gpu_env
    [[ -f $OV_ROOT/install/setupvars.sh ]] || die "OpenVINO not built: run '$0 ov'"
    set --
    source "$OV_ROOT/install/setupvars.sh" >/dev/null
    source "$WORK/bench-venv/bin/activate"
}

stage_deps() {
    log "deps"
    local ok=1
    for t in git g++ cmake ninja python3; do command -v $t >/dev/null || { echo "missing: $t" >&2; ok=0; }; done
    command -v cmake >/dev/null && echo "cmake $(cmake --version | head -1 | awk '{print $3}') (need >= 3.26)"
    g++ --version | head -1
    python3 -c 'import sys; assert sys.version_info >= (3, 11), sys.version; print("python", sys.version.split()[0])' ||
        { echo "need python >= 3.11" >&2; ok=0; }
    compgen -G "/usr/lib64/libOpenCL.so*" >/dev/null || compgen -G "/usr/lib/x86_64-linux-gnu/libOpenCL.so*" >/dev/null ||
        { echo "missing: OpenCL ICD loader (ocl-icd / ocl-icd-libopencl1 + ocl-icd-devel / ocl-icd-opencl-dev)" >&2; ok=0; }
    gpu_env
    if command -v clinfo >/dev/null; then
        clinfo -l 2>/dev/null | grep -i "intel" || echo "warning: clinfo sees no Intel GPU on this node (fine on a build node)" >&2
    fi
    [[ -f $GPU_VARS ]] && echo "GPU runtime: $GPU_VARS" ||
        echo "note: no GPU_VARS script; using the system Intel compute-runtime (intel-opencl-icd + IGC)" >&2
    [[ -f $TERNOCL/int2_fp16_upcvt.cl ]] || { echo "TernOCL kernels not found at $TERNOCL" >&2; ok=0; }
    ((ok)) || die "install the missing dependencies above"
    echo "tested with: GCC 14.3, Python 3.12, Intel compute-runtime 26.44, OpenVINO + GenAI master 2026-12-16, Arc Pro B70"
}

stage_ov() {
    log "OpenVINO + GenAI (master) -> $OV_ROOT/install"
    cd "$WORK"
    if [[ ! -d openvino ]]; then
        git clone https://github.com/openvinotoolkit/openvino.git
        (cd openvino && git submodule update --init --recursive)   # includes thirdparty/TernOCL
    fi
    [[ -d openvino.genai ]] || git clone --recursive https://github.com/openvinotoolkit/openvino.genai.git
    if [[ ! -x bench-venv/bin/python ]]; then
        python3 -m venv bench-venv
        bench-venv/bin/pip install -q -U pip
        for t in llm_bench who_what_benchmark; do
            bench-venv/bin/pip install -q -r openvino.genai/tools/$t/requirements.txt
        done
        # BKM: hf CLI for the download; huggingface_hub < 2 (transformers breaks on 2.x);
        # pip's openvino wheels must go: this build's packages are used instead
        bench-venv/bin/pip install -q "huggingface_hub<2" numpy
        bench-venv/bin/pip uninstall -q -y openvino openvino-tokenizers openvino-genai || true
    fi
    if [[ ! -f $OV_ROOT/install/setupvars.sh ]]; then
        cd "$OV_ROOT"
        cmake -B build -G Ninja \
            -DCMAKE_BUILD_TYPE=Release \
            -DCMAKE_INSTALL_PREFIX="$OV_ROOT/install" \
            -DOPENVINO_EXTRA_MODULES="$WORK/openvino.genai" \
            -DENABLE_PYTHON=ON -DPython3_EXECUTABLE="$WORK/bench-venv/bin/python" \
            -DGPU_RT_TYPE=OCL -DENABLE_SYSTEM_OPENCL=OFF \
            -DENABLE_INTEL_CPU=ON -DENABLE_INTEL_NPU=OFF \
            -DENABLE_SAMPLES=OFF -DENABLE_TESTS=OFF \
            -DENABLE_OV_ONNX_FRONTEND=OFF -DENABLE_OV_PADDLE_FRONTEND=OFF -DENABLE_OV_PYTORCH_FRONTEND=OFF \
            -DENABLE_OV_TF_FRONTEND=OFF -DENABLE_OV_TF_LITE_FRONTEND=OFF -DENABLE_OV_JAX_FRONTEND=OFF \
            -DCMAKE_POLICY_VERSION_MINIMUM=3.5
        cmake --build build -j "$JOBS"
        cmake --install build >/dev/null
    fi
    ov_env
    python -c "import openvino as ov, openvino_genai; print('OpenVINO', ov.get_version(), ov.Core().available_devices)"
}

stage_model() {
    log "model -> $BONSAI_GGUF"
    [[ -s $BONSAI_GGUF ]] && { echo "already there"; return; }
    ov_env
    hf download prism-ml/Ternary-Bonsai-2-27B-gguf Ternary-Bonsai-2-27B-PQ2_0.gguf --local-dir "$(dirname "$BONSAI_GGUF")"
}

stage_build() {
    log "engine -> $HERE/bonsai"
    cd "$HERE"
    local inc=""
    [[ -f /usr/include/CL/cl.h ]] || inc="-I$OV_ROOT/thirdparty/ocl/cl_headers"   # OpenCL headers from the OV tree
    g++ -O2 -std=c++17 -fopenmp $inc -o bonsai bonsai.cpp -lOpenCL
    cat bonsai_head.cl bonsai_body.cl > bonsai.cl
    # BKM: the decode kernel must not spill (any spill slows every phase); needs ocloc from the GPU runtime
    gpu_env
    if command -v ocloc >/dev/null; then
        ./spill.sh bonsai_body.cl 2>&1 | tail -1
        SOPTS=-DDEC_LONG ./spill.sh bonsai_body.cl 2>&1 | tail -1
    fi
}

# the engine: kernels are compiled at run time from MK_DIR + TERNOCL; prefill limits sized to the prompt
engine() {  # ids n_gen
    local n=$(wc -w < "$1")
    MK_PF_MAX=$((n > 2048 ? n : 2048)) MK_MAXPOS=$((n + 256 > 4096 ? n + 256 : 4096)) ./bonsai "$BONSAI_GGUF" "$1" "$2"
}

stage_run() {
    log "run: 60-token chat prompt, 256 tokens, vs OpenVINO greedy"
    ov_env
    cd "$HERE"
    [[ -x bonsai ]] || stage_build
    python run.py ids --prompt "Explain photosynthesis in two sentences." --out "$OUT/ids.txt"
    engine "$OUT/ids.txt" 256 > "$OUT/gen.txt"
    python run.py text --ids "$OUT/gen.txt"
    [[ -s $OUT/ref_256.txt ]] || python run.py ref --ids "$OUT/ids.txt" --n 256 --out "$OUT/ref_256.txt"
    echo -n "megakernel vs OpenVINO greedy: "; python run.py cmp "$OUT/gen.txt" "$OUT/ref_256.txt"
}

stage_bench() {
    log "bench: prefill + 128-token decode, megakernel vs OpenVINO int8 prefill"
    ov_env
    cd "$HERE"
    [[ -x bonsai ]] || stage_build
    cat README.md bonsai.cpp prefill_mk.cl bonsai_body.cl > "$OUT/longdoc.txt"   # text for long prompts
    for n in ${NS:-60 1024 2048 4096 8192}; do
        local f=$OUT/ids_$n.txt
        if [[ $n == 60 ]]; then
            python run.py ids --out "$f" 2>/dev/null
        else
            python run.py longids --n "$n" --file "$OUT/longdoc.txt" --out "$f" 2>/dev/null
        fi
        echo "--- $(wc -w < "$f") prompt tokens"
        # BKM: warm timing (8 prefills, best); the first prefill after load pays weight first-touch
        echo "prefill megakernel: $(MK_PF_BENCH=1 engine "$f" 2 2>&1 >/dev/null | grep -oE 'best [0-9.]+ ms')"
        engine "$f" 128 2>&1 >"$OUT/gen128_$n.txt" | grep "prompt"
        # BKM: OV int8 prefill needs OV_GPU_TERNOCL_INT2_INT8_PREFILL=1 (run.py --int8); --vary changes one token per
        # run, otherwise OV's prefix cache makes repeated prompts look ~2.5x faster
        python run.py ttft --ids "$f" --int8 --vary --n 128 2>&1 | grep TTFT | grep -v warm-up | tail -1
        python run.py ttft --ids "$f" --int8 --n 128 --out "$OUT/ov128_$n.txt" >/dev/null 2>&1
        echo -n "tokens megakernel vs OV int8: "; python run.py cmp "$OUT/gen128_$n.txt" "$OUT/ov128_$n.txt"
    done
}

stages=("$@")
[[ ${#stages[@]} == 0 || ${stages[0]} == all ]] && stages=(deps ov model build run)
for s in "${stages[@]}"; do
    case $s in
        deps | ov | model | build | run | bench) "stage_$s" ;;
        *) die "unknown stage '$s' (deps ov model build run bench all)" ;;
    esac
done
