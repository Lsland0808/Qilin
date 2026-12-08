#!/usr/bin/env bash
# Download pinned public assets for the detached GPU queue.
set -euo pipefail
model=${1:?Usage: bash repro/weights.sh bert-base-chinese|Qwen2-VL-7B-Instruct}
models=${QILIN_MODELS:-/root/lixuanlin/models/qilin-official}
hf=${QILIN_HF:-/root/project/Qilin-Search-Rec-System/.venv/bin/hf}
output="$models/$model"
mkdir -p "$output"
exec 9>"$output/.repro-download.lock"
flock 9
if [[ -s "$output/.repro-ready" ]]; then
    exit 0
fi
case $model in
    bert-base-chinese)
        repo=google-bert/bert-base-chinese
        revision=8f23c25b06e129b6c986331a13d8d025a92cf0ea
        weights='3404a1ffd8da507042e8161013ba2a4fc49858b4e3f8fbf5ce5724f94883aec3  model.safetensors'
        ;;
    Qwen2-VL-7B-Instruct)
        repo=Qwen/Qwen2-VL-7B-Instruct
        revision=eed13092ef92e448dd6875b2a00151bd3f7db0ac
        weights='eab4f4dc1abf860794c98ce3759b4ace1059fc0fc041ede76b88988b3557c132  model-00001-of-00005.safetensors
0546b7cd070ff239de0f61a28770de6a0ac517ad313071e151653e38911ffb25  model-00002-of-00005.safetensors
11368ea1e9c0039ca54012a74ac32d543a9e9d980b2d0ad7e93af0341ace1fe6  model-00003-of-00005.safetensors
381e110d74db594cc24956af0e74a01ae02104497113a78926990c5bd1f395f6  model-00004-of-00005.safetensors
e76ec4dc2e7c0dcbe3432e58fae08e62204a2ef2323069d85c8fa0affb87332a  model-00005-of-00005.safetensors'
        ;;
    *) echo "Unknown asset: $model" >&2; exit 2 ;;
esac
export HF_HUB_DISABLE_XET=1 HF_HUB_DOWNLOAD_TIMEOUT=120 HF_HUB_ETAG_TIMEOUT=30
unset HF_HUB_OFFLINE
verify_weights() {
    (cd "$output"; printf '%s\n' "$weights" | sha256sum --check)
}
if ! verify_weights || [[ ! -s "$output/config.json" || ! -s "$output/tokenizer.json" ]]; then
    if [[ -z ${HF_ENDPOINT:-} ]]; then
        if curl -fsSI --max-time 6 "https://huggingface.co/$repo/resolve/$revision/config.json" >/dev/null; then
            export HF_ENDPOINT=https://huggingface.co
        else
            export HF_ENDPOINT=https://hf-mirror.com
        fi
    fi
    for attempt in 1 2 3; do
        printf 'DOWNLOAD %s repo=%s revision=%s endpoint=%s attempt=%s\n' "$(date -Iseconds)" "$repo" "$revision" "$HF_ENDPOINT" "$attempt"
        if "$hf" download "$repo" --revision "$revision" --local-dir "$output" \
            --include '*.json' '*.safetensors' 'vocab.txt' 'merges.txt' 'tokenizer.model' --max-workers 5; then
            break
        fi
        sleep 10
    done
    verify_weights
fi
for file in config.json tokenizer.json tokenizer_config.json; do [[ -s "$output/$file" ]]; done
if [[ $model == Qwen2-VL-7B-Instruct ]]; then
    for file in model.safetensors.index.json preprocessor_config.json; do [[ -s "$output/$file" ]]; done
fi
printf 'repo=%s\nrevision=%s\n%s\n' "$repo" "$revision" "$weights" > "$output/.repro-ready.tmp"
mv -T "$output/.repro-ready.tmp" "$output/.repro-ready"
