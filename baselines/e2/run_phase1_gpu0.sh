#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
base=/root/lixuanlin/project1
out=$base/runs/e2-mt/mt-joint-v1
mkdir -p "$out"
exec >>"$out/queue.log" 2>&1
exec 9>"$out/queue.lock"
flock -n 9 || exit 1
export CUDA_VISIBLE_DEVICES=0 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=2026 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="$base/e1/deps:$base/runs/qilin-234/setup/site:$base/runs/qilin-234/setup/aio"
while true; do
  busy=$(nvidia-smi -i 0 --query-compute-apps=pid --format=csv,noheader)
  [[ -n "$busy" ]] || break
  echo '{"stage":"waiting_GPU0"}' > "$out/status.json"
  sleep 60
done
exec /root/miniconda3/envs/lcr-ser/bin/python -u queue_phase1.py
