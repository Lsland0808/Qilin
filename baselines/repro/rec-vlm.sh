#!/usr/bin/env bash
# Run only Project 1 Rec VLM on zgc-v100-2. Re-run to resume.
set -euo pipefail
cd "$(dirname "$0")/.."
root=/root/lixuanlin/project1/runs/qilin-234
work=$root/v100-2-rec-20261212
session=qilin-rec-vlm
mkdir -p "$work"
if [[ ${1:-} != --worker ]]; then
    if tmux has-session -t "=$session" 2>/dev/null; then echo "$session already exists"; exit 0; fi
    tmux new-session -d -s "$session" -c "$PWD" "bash repro/rec-vlm.sh --worker >>$work/queue.log 2>&1"
    echo "$session $work/queue.log"
    exit 0
fi
exec 9>"$work/worker.lock"
flock -n 9 || exit 1
trap 'echo "$(date -Iseconds) QUEUE_EXIT=$?"' EXIT
echo "$(date -Iseconds) host=$(hostname) git=$(git rev-parse HEAD)"
export CUDA_VISIBLE_DEVICES=0 ACCELERATE_MIXED_PRECISION=no OMP_NUM_THREADS=8
export PYTHONPATH="$root/setup/site:$root/setup/aio" HF_DATASETS_CACHE="$work/cache"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=2026 PYTHONDONTWRITEBYTECODE=1
python=/root/venvs/qilin-rec/bin/python
models=/root/lixuanlin/models/qilin-official
test -s "$models/Qwen2-VL-7B-Instruct/.repro-ready"
out=$work/vlm7b-recommendation
probe=$work/validate-vlm7b-recommendation
[[ ! -f $out/complete ]] || exit 0
stage() {
    local dir=$1 idle=0 active
    shift
    while (( idle < 3 )); do
        active=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
        if [[ -z $active ]]; then idle=$((idle+1)); else idle=0; echo "GPU_WAIT $active"; fi
        if (( idle < 3 )); then sleep 10; fi
    done
    if [[ -e $dir && ! -f $dir/resume.pt ]]; then mv -T "$dir" "$dir.attempt-$(date +%s%N)"; fi
    log="$dir.$(date +%s%N).log"
    ln -sfn "$(basename "$log")" "$dir.log"
    echo "$(date -Iseconds) START $log $*"
    "$python" -u repro/run.py train recommendation "$dir" --data /root/lixuanlin/data/qilin/datasets \
        --models "$models" --model vlm7b --resumable-vlm "$@" >"$log" 2>&1 || { tail -30 "$log"; exit 1; }
}
if [[ ! -f $probe/validated ]]; then
    if [[ ! -f $probe/resume.pt ]]; then
        stage "$probe" --checkpoint-every 2 --stop-after-updates 2
        test -s "$probe/resume.pt"
    fi
    stage "$probe" --checkpoint-every 2 --stop-after-updates 4 --probe-eval
    grep -q '^RESUME_LOADED ' "$log"
    grep -q '^VLM_PROBE_EVAL_OK' "$log"
    touch "$probe/validated"
    echo "REC_VALIDATED"
fi
stage "$out" --checkpoint-every 500
test -s "$out/metrics.json"
test -f "$out/complete"
echo REC_COMPLETE
