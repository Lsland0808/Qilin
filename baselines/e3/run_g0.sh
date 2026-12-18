#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=/root/lixuanlin/project1/runs/e3-g0/qwen25-3b-v1
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
exec 9>"$out/queue.lock"
flock -n 9 || exit 1
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONHASHSEED=2026
py=/root/venvs/qilin-rec/bin/python
while tmux has-session -t '=project1-e3-g0-weights' 2>/dev/null; do
  echo '{"stage":"waiting_weight_download"}' > "$out/status.json"
  sleep 10
done
exec "$py" -u queue_g0.py
