"""Resume the pinned Qwen2-VL weights using verified HTTP byte ranges."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

REPO = "Qwen/Qwen2-VL-7B-Instruct"
REVISION = "eed13092ef92e448dd6875b2a00151bd3f7db0ac"
HF = "https://hf-mirror.com"
MODELSCOPE = "https://www.modelscope.cn"
CHUNK = 2 << 20


def digest(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(2 << 20), b""):
            hasher.update(block)
    return hasher.hexdigest()


def http(url):
    return subprocess.check_output(["curl", "-fLsS", "--retry", "3", "--max-time", "60", url])


def download_range(file, start, stop, size, name):
    sources = [
        f"{MODELSCOPE}/models/{REPO}/resolve/master/{name}",
        f"{HF}/{REPO}/resolve/{REVISION}/{name}",
    ]
    position = start
    for attempt in range(8):
        with tempfile.NamedTemporaryFile() as headers:
            response = subprocess.run(
                ["curl", "-fLsS", "--max-time", "45", "-D", headers.name,
                 "-r", f"{position}-{stop - 1}", sources[attempt % len(sources)]],
                capture_output=True,
            )
            ranges = re.findall(
                r"^content-range: bytes (\d+)-(\d+)/(\d+)\s*$",
                Path(headers.name).read_text(errors="replace"), re.I | re.M,
            )
        if not ranges or tuple(map(int, ranges[-1])) != (position, stop - 1, size):
            continue
        count = len(response.stdout)
        if count == 0 or count > stop - position:
            continue
        if os.pwrite(file, response.stdout, position) != count:
            raise IOError(f"Short write at {name}:{position}")
        position += count
        if position == stop:
            return
    raise RuntimeError(f"Could not fetch {name} at {position}:{stop}")


def resume_prefix(output, target, checksum, size):
    cache = output / ".cache/huggingface/download"
    for partial in cache.glob(f"*.{checksum}.incomplete"):
        limit = min(size, partial.stat().st_size)
        limit -= limit % CHUNK
        with partial.open("rb") as source:
            for position in range(0, limit, CHUNK):
                data = source.read(CHUNK)
                if len(data) != CHUNK:
                    return position
                if os.pwrite(target, data, position) != CHUNK:
                    raise IOError(f"Short write while copying {partial}")
        return limit
    return 0


def fetch_weight(executor, output, scratch, entry):
    name, size, checksum = entry["path"], entry["size"], entry["lfs"]["oid"]
    destination = output / name
    if destination.is_file() and destination.stat().st_size == size and digest(destination) == checksum:
        print(f"VERIFIED {name} already present", flush=True)
        return
    temp_file = scratch / name
    for accept_prefix in (True, False):
        with temp_file.open("w+b") as temporary:
            file = temporary.fileno()
            os.ftruncate(file, size)
            start = resume_prefix(output, file, checksum, size) if accept_prefix else 0
            print(f"FETCH {name} bytes={size} verified_at_end prefix_bytes={start}", flush=True)
            jobs = [
                executor.submit(download_range, file, offset, min(offset + CHUNK, size), size, name)
                for offset in range(start, size, CHUNK)
            ]
            for index, job in enumerate(as_completed(jobs), 1):
                job.result()
                if index % 32 == 0 or index == len(jobs):
                    print(f"RANGES {name} {index}/{len(jobs)}", flush=True)
            os.fsync(file)
        if digest(temp_file) == checksum:
            break
        if not accept_prefix:
            raise ValueError(f"SHA-256 mismatch for {name}")
        print(f"PREFIX_CHECKSUM_MISMATCH {name}; retrying without cached prefix", flush=True)
    staged = destination.with_suffix(".range-upload")
    shutil.copyfile(temp_file, staged)
    if digest(staged) != checksum:
        raise IOError(f"SHA-256 mismatch after storage copy for {name}")
    staged.replace(destination)
    temp_file.unlink()
    print(f"VERIFIED {name} {checksum}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    model_tree = json.loads(http(f"{HF}/api/models/{REPO}/tree/{REVISION}"))
    weights = sorted((f for f in model_tree if f["path"].endswith(".safetensors")), key=lambda f: f["path"])
    if len(weights) != 5:
        raise ValueError("Pinned Qwen2-VL revision should contain five safetensors shards")
    args.output.mkdir(parents=True, exist_ok=True)
    metadata = {"config.json", "generation_config.json", "chat_template.json", "tokenizer.json",
                "tokenizer_config.json", "preprocessor_config.json", "merges.txt", "vocab.json",
                "model.safetensors.index.json"}
    by_path = {entry["path"]: entry for entry in model_tree}
    for file in sorted(metadata):
        path = args.output / file
        entry = by_path[file]
        body = path.read_bytes() if path.is_file() else b""
        header = f"blob {entry['size']}\0".encode()
        if len(body) == entry["size"] and hashlib.sha1(header + body).hexdigest() == entry["oid"]:
            continue
        body = http(f"{HF}/{REPO}/resolve/{REVISION}/{file}")
        if len(body) != entry["size"] or hashlib.sha1(header + body).hexdigest() != entry["oid"]:
            raise ValueError(f"Pinned metadata integrity check failed: {file}")
        staged = args.output / f"{file}.range-tmp"
        staged.write_bytes(body)
        staged.replace(path)
    with tempfile.TemporaryDirectory(prefix="qilin-qwen-ranges-") as folder:
        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            for entry in weights:
                fetch_weight(executor, args.output, Path(folder), entry)
    manifest = {"repo": REPO, "revision": REVISION, "sha256": {f["path"]: f["lfs"]["oid"] for f in weights}}
    staged = args.output / ".repro-ready.ranges"
    staged.write_text(json.dumps(manifest, indent=2) + "\n")
    staged.replace(args.output / ".repro-ready")
    print("WEIGHTS_READY Qwen2-VL-7B-Instruct", flush=True)


if __name__ == "__main__":
    main()
