#!/usr/bin/env bash
# Pass the same GPU ID twice to run the frameworks sequentially.
set -euo pipefail
if [[ $# -ne 5 || ! $1 =~ ^(modelnet10|scanobjectnn)$ ]]; then
    echo "Usage: $0 modelnet10|scanobjectnn INPUT.npz OUTPUT_DIR JITTOR_GPU PYTORCH_GPU" >&2
    exit 2
fi
dataset=$1
input=$(realpath "$2")
out=$(realpath -m "$3")
jt_gpu=$4
pt_gpu=$5
cd "$(dirname "$0")/../.."
if [[ ! -f "$input" ]]; then
    echo "Missing prepared input: $input" >&2
    exit 1
fi
mkdir -p "$(dirname "$out")"
mkdir "$out"
mkdir "$out/logs"

run_framework() (
    framework=$1
    device=$2
    stage=$3
    shift 3
    python=.venv/bin/python
    if [[ $framework == jittor ]]; then
        python=.venv-jittor/bin/python
        if [[ ${POINTCLIP_JITTOR_CUDNN:-0} == 1 ]]; then
            source configs/environment/fewshot_cuda.sh
        fi
    fi
    export CUDA_VISIBLE_DEVICES="$device"
    exec "$python" -u -m scripts.zeroshot.table1 --framework "$framework" \
        --dataset "$dataset" --input "$input" --batch-size 8 --output "$out/$stage/$framework" "$@"
)

for stage in audit full; do
    extra=()
    if [[ $stage == audit ]]; then
        extra=(--audit)
    fi
    mkdir "$out/$stage"
    echo "Starting $stage. Logs: $out/logs"
    jt_log="$out/logs/${stage}_jittor.log"
    pt_log="$out/logs/${stage}_pytorch.log"
    if [[ $jt_gpu == "$pt_gpu" ]]; then
        run_framework jittor "$jt_gpu" "$stage" "${extra[@]}" > "$jt_log" 2>&1
        run_framework pytorch "$pt_gpu" "$stage" "${extra[@]}" > "$pt_log" 2>&1
    else
        run_framework jittor "$jt_gpu" "$stage" "${extra[@]}" > "$jt_log" 2>&1 &
        jt_pid=$!
        run_framework pytorch "$pt_gpu" "$stage" "${extra[@]}" > "$pt_log" 2>&1 &
        pt_pid=$!
        status=0
        wait "$jt_pid" || status=1
        wait "$pt_pid" || status=1
        if [[ $status != 0 ]]; then
            echo "$stage inference failed; see $out/logs" >&2
            exit 1
        fi
    fi
    .venv/bin/python tools/compare_table1.py --prepared "$input" \
        --jittor "$out/$stage/jittor/predictions.npz" --pytorch "$out/$stage/pytorch/predictions.npz" \
        --output "$out/$stage/comparison" "${extra[@]}" > "$out/logs/${stage}_comparison.log" 2>&1
    echo "$stage comparison passed"
done
