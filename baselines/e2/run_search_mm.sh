#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=/root/lixuanlin/project1/runs/e2-search/search-mm-v1
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
exec 9>"$out/queue.lock"
flock -n 9 || exit 1
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 PYTHONHASHSEED=2026 PYTHONDONTWRITEBYTECODE=1
busy=$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$busy" ]];then echo "GPU 1 busy";exit 2;fi
exec /root/venvs/qilin-rec/bin/python -u multimodal.py "$out"
