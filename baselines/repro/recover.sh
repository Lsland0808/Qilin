#!/usr/bin/env bash
# Launch one recovery queue in tmux and keep both queue and bootstrap logs.
set -euo pipefail
cd "$(dirname "$0")/.."
run_id=${1:-v100-recovery-20261209}
mode=${2:-recovery}
[[ $run_id =~ ^[a-zA-Z0-9_-]+$ ]]
case $mode in recovery|dcn-only|vlm-only|vlm-check) ;; *) exit 2 ;; esac
root=${QILIN_RUN_ROOT:-/root/lixuanlin/project1/runs/qilin-234}
session="qilin-$run_id"
mkdir -p "$root/$run_id"
if tmux has-session -t "=$session" 2>/dev/null; then
    echo "Already running or retained after failure: $session"
    exit 0
fi
printf -v launch 'cd %q && env QILIN_RUN_ROOT=%q bash repro/queue.sh %q %q >>%q 2>&1; rc=$?; echo QUEUE_EXIT=$rc; if [ $rc -ne 0 ]; then exec bash; fi' \
    "$PWD" "$root" "$run_id" "$mode" "$root/$run_id/tmux-launch.log"
tmux new-session -d -s "$session" "$launch"
tmux has-session -t "=$session"
printf 'TMUX=%s\nLOG=%s/%s/queue.log\n' "$session" "$root" "$run_id"
