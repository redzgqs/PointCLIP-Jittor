#!/usr/bin/env bash
# bash tools/online_rn101/run.sh runs/online/new-run 0 1
set -eu
cd "$(dirname "$0")/../.."
out=${1:?output directory}
pt_gpu=${2:?PyTorch GPU index}
jt_gpu=${3:?Jittor GPU index}
[[ "$pt_gpu" != "$jt_gpu" ]]
mkdir -p "$(dirname "$out")"
mkdir "$out"
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 NVIDIA_TF32_OVERRIDE=0
launch() (
    set -e
    framework=$1
    CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$2" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES
    py=.venv/bin/python
    if [[ $framework == jittor ]]; then
        source configs/environment/fewshot_cuda.sh
        py=.venv-jittor/bin/python
    fi
    exec "$py" -u tools/online_rn101/train.py "$framework" --output "$out" --paired
)
launch pytorch "$pt_gpu" >"$out/pytorch.log" 2>&1 &
pt=$!
launch jittor "$jt_gpu" >"$out/jittor.log" 2>&1 &
jt=$!
ps=0; js=0
wait "$pt" || ps=$?
wait "$jt" || js=$?
echo "pytorch=$ps jittor=$js" | tee "$out/status.txt"
[[ $ps == 0 && $js == 0 ]]
