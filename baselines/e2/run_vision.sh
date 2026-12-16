#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=/root/lixuanlin/project1
out=$base/runs/e2-vision/search-qwen2vl-v1
mkdir -p "$out"
exec >>"$out/extract.log" 2>&1
exec 9>"$out/vision.lock"
flock -n 9 || exit 1
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
if [[ -n $(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader) ]];then echo "GPU 1 busy, waiting for manual restart";exit 2;fi
/root/venvs/qilin-rec/bin/python -u extract_visual.py "$out"
