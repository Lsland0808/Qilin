#!/usr/bin/env bash
# Run one job at a time on the visible V100. A completed stage is reused.
set -euo pipefail
cd "$(dirname "$0")/.."

runs=${QILIN_RUN_ROOT:-/root/lixuanlin/project1/runs/qilin-234}
data=${QILIN_DATASETS:-/root/lixuanlin/data/qilin/datasets}
models=${QILIN_MODELS:-/root/lixuanlin/models/qilin-official}
python=${QILIN_PYTHON:-/root/project/Qilin-Search-Rec-System/.venv/bin/python}
run_id=${1:?Usage: bash repro/queue.sh RUN_ID [all|smoke|full|recovery|dcn-only|vlm-only|vlm-check]}
mode=${2:-all}
case $mode in all|smoke|full|recovery|dcn-only|vlm-only|vlm-check) ;; *) exit 2 ;; esac
[[ $run_id =~ ^[a-zA-Z0-9_-]+$ ]]
work=$runs/$run_id
mkdir -p "$work" "$runs/cache"
exec 9>"$runs/queue.lock"
flock -n 9 || { echo "A Qilin baseline queue already holds the GPU lock"; exit 1; }

export PYTHONPATH="$runs/setup/site:$runs/setup/aio${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}
export HF_DATASETS_CACHE="$runs/cache/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=2026 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=8
exec > >(tee -a "$work/queue.log") 2>&1

printf '%s START run=%s mode=%s git=%s GPU=%s\n' "$(date -Iseconds)" "$run_id" "$mode" "$(git rev-parse HEAD)" "$CUDA_VISIBLE_DEVICES"
[[ -f "$runs/setup/env.ready" ]]
"$python" -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0))'

case $mode in
    dcn-only) needed_models=(bert-base-chinese) ;;
    vlm-only|vlm-check) needed_models=(Qwen2-VL-7B-Instruct) ;;
    *) needed_models=(bert-base-chinese Qwen2-VL-7B-Instruct) ;;
esac
for model in "${needed_models[@]}"; do
    if [[ ! -s "$models/$model/.repro-ready" ]]; then
        QILIN_MODELS="$models" bash repro/weights.sh "$model" >> "$work/download-$model.log" 2>&1 &
    fi
done

wait_weights() {
    local name=$1
    local deadline=$((SECONDS + 10800))
    echo "WEIGHTS_WAIT $name"
    until [[ -f "$models/$name/.repro-ready" ]]; do
        if (( SECONDS >= deadline )); then
            echo "WEIGHTS_TIMEOUT $name"
            return 1
        fi
        sleep 5
    done
    echo "WEIGHTS_READY $name"
}

wait_gpu() {
    local device=${CUDA_VISIBLE_DEVICES}
    [[ $device =~ ^[0-9]+$ ]] || { echo "Recovery requires a single numeric GPU"; return 1; }
    local active idle=0 reported=0
    while (( idle < 3 )); do
        active=$(nvidia-smi -i "$device" --query-compute-apps=pid --format=csv,noheader,nounits) || return 1
        if [[ -z $active ]]; then
            idle=$((idle + 1))
        else
            idle=0
            if (( !reported )); then
                echo "GPU_WAIT device=$device busy_pids=$(echo "$active" | paste -sd,)"
                reported=1
            fi
        fi
        if (( idle < 3 )); then sleep 10; fi
    done
    echo "GPU_READY device=$device"
}

stage() {
    local id=$1
    shift
    local output="$work/$id"
    if [[ -f "$output/complete" ]]; then
        echo "STAGE_REUSE $id"
        return
    fi
    local action=$1 scene=$2
    shift 2
    local resumable=0 probe=0
    for arg in "$@"; do
        case $arg in
            --resumable-vlm) resumable=1 ;;
            --stop-after-updates) probe=1 ;;
        esac
    done
    case $mode in
        recovery|dcn-only|vlm-only|vlm-check) wait_gpu || return 1 ;;
    esac
    if [[ -e $output && $action != encode ]] && { (( !resumable )) || [[ ! -f "$output/resume.pt" ]]; }; then
        mv -T "$output" "$output.attempt-$(date +%s%N)" || return 1
    fi
    printf '%s STAGE_START %s\n' "$(date -Iseconds)" "$id"
    local log="$work/$id.$(date +%s%N).log"
    ln -sfn "$(basename "$log")" "$work/$id.log"
    printf 'COMMAND'
    printf ' %q' "$python" -u repro/run.py "$action" "$scene" "$output" --data "$data" "$@"
    printf '\n'
    if ! "$python" -u repro/run.py "$action" "$scene" "$output" --data "$data" "$@" >"$log" 2>&1; then
        echo "STAGE_FAILED $id $log"
        tail -30 "$log"
        return 1
    fi
    if (( probe )); then
        [[ -f "$output/resume.pt" ]] && grep -q '^VLM_CHECK_PAUSED ' "$log" || return 1
    else
        [[ -f "$output/complete" ]] || return 1
    fi
    printf '%s STAGE_DONE %s\n' "$(date -Iseconds)" "$id"
}

train() {
    local id=$1 scene=$2 model=$3
    shift 3
    local precision=fp16
    [[ $model != dcn ]] || precision=no
    ACCELERATE_MIXED_PRECISION=$precision stage "$id" train "$scene" --models "$models" --model "$model" "$@"
}

text_smoke() {
    wait_weights bert-base-chinese
    for scene in search recommendation; do
        train "smoke-cross-$scene" "$scene" cross --smoke
        train "smoke-dpr-$scene" "$scene" dpr --smoke
        train "smoke-dcn-$scene" "$scene" dcn --smoke --dpr-checkpoint "$work/smoke-dpr-$scene/checkpoint"
    done
}

vision_smoke() {
    wait_weights Qwen2-VL-7B-Instruct
    for scene in search recommendation; do
        train "smoke-vlm7b-$scene" "$scene" vlm7b --smoke
    done
}

recover_dcn() {
    local scene=$1
    train "dpr-$scene" "$scene" dpr || return 1
    stage "features-$scene" encode "$scene" --dpr-checkpoint "$work/dpr-$scene/checkpoint" || return 1
    train "dcn-$scene" "$scene" dcn --features "$work/features-$scene"
}

validate_vlm() {
    local scene=$1 id="validate-vlm7b-$1"
    [[ ! -f "$work/$id/validated" ]] || return 0
    if [[ ! -f "$work/$id/resume.pt" ]]; then
        ACCELERATE_MIXED_PRECISION=no stage "$id" train "$scene" --models "$models" --model vlm7b \
            --resumable-vlm --checkpoint-every 2 --stop-after-updates 2 || return 1
    fi
    ACCELERATE_MIXED_PRECISION=no stage "$id" train "$scene" --models "$models" --model vlm7b \
        --resumable-vlm --checkpoint-every 2 --stop-after-updates 4 --probe-eval || return 1
    grep -q '^RESUME_LOADED ' "$work/$id.log" && grep -q '^VLM_PROBE_EVAL_OK' "$work/$id.log" || return 1
    touch "$work/$id/validated"
}

recover_vlm() {
    local scene=$1
    validate_vlm "$scene" || return 1
    if [[ $mode != vlm-check ]]; then
        ACCELERATE_MIXED_PRECISION=no stage "vlm7b-$scene" train "$scene" --models "$models" \
            --model vlm7b --resumable-vlm
    fi
}

case $mode in
recovery|dcn-only|vlm-only|vlm-check)
    failed=0
    if [[ $mode == recovery || $mode == dcn-only ]]; then
        if wait_weights bert-base-chinese; then
            for scene in search recommendation; do
                if ! recover_dcn "$scene"; then echo "ROUTE_FAILED DCN $scene"; failed=1; fi
            done
        else
            failed=1
        fi
    fi
    if [[ $mode != dcn-only ]]; then
        if wait_weights Qwen2-VL-7B-Instruct; then
            for scene in search recommendation; do
                if ! recover_vlm "$scene"; then echo "ROUTE_FAILED VLM $scene"; failed=1; fi
            done
        else
            failed=1
        fi
    fi
    echo "RECOVERY_EXIT=$failed"
    if (( !failed )); then touch "$work/$mode-complete"; fi
    exit "$failed"
    ;;
esac

if [[ $mode != full ]]; then
    text_smoke
    if [[ $mode == all && ! -s "$models/Qwen2-VL-7B-Instruct/.repro-ready" ]]; then
        echo "VLM download is pending; use the GPU for the verified Search cross-encoder"
        train cross-search search cross
    fi
    vision_smoke
    touch "$work/smoke-complete"
fi

if [[ $mode != smoke ]]; then
    wait_weights bert-base-chinese
    for scene in search recommendation; do
        train "cross-$scene" "$scene" cross
    done
    wait_weights Qwen2-VL-7B-Instruct
    for scene in search recommendation; do
        train "vlm7b-$scene" "$scene" vlm7b
    done
    for scene in search recommendation; do
        train "dpr-$scene" "$scene" dpr
        stage "features-$scene" encode "$scene" --dpr-checkpoint "$work/dpr-$scene/checkpoint"
        train "dcn-$scene" "$scene" dcn --features "$work/features-$scene"
    done
    touch "$work/full-complete"
fi
echo "QUEUE_DONE $run_id $mode"
