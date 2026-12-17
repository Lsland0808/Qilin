#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=/root/lixuanlin/project1
out=$base/runs/e2-rec/rec-mm-v1
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
exec 9>"$out/queue.lock"
flock -n 9 || exit 1
export QILIN_E1_SCENE=recommendation CUDA_VISIBLE_DEVICES=1 PYTHONHASHSEED=2026
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4
export PYTHONPATH="$base/e1/deps:$base/runs/qilin-234/setup/site:$base/runs/qilin-234/setup/aio"
exec /root/miniconda3/envs/lcr-ser/bin/python -u rec_queue.py
