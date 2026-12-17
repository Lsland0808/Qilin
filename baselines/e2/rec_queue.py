"""CPU-only dependency gate. The trainer replaces this process after release."""

import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path("/root/lixuanlin/project1/runs")
E1 = ROOT / "e1-rec/rec-dual-v1"
VIS = ROOT / "e2-vision/rec-qwen2vl-v1"
OUT = ROOT / "e2-rec/rec-mm-v1"
FOLDS = ("B", "C", "D", "E", "T1", "T2")


def status(out, state, **details):
    tmp = out / "status.tmp"
    record = dict(state=state, time=time.time(), **details)
    tmp.write_text(json.dumps(record, indent=2))
    tmp.replace(out / "status.json")
    print(time.ctime(), record, flush=True)


def prerequisites(e1, vis):
    waiting = []
    for folder, marker, key in [
        (e1, "report.done", "hash"),
        (vis, "vision.done", "fingerprint"),
    ]:
        info = json.loads((folder / "status.json").read_text())
        if info["state"] in ("failed", "blocked"):
            raise RuntimeError(f"{folder}: {info}")
        if info["state"] != "completed" or not (folder / marker).exists():
            waiting.append(folder.name)
            continue
        expected = json.loads((folder / "manifest.json").read_text())[key]
        if not expected or (folder / marker).read_text().strip() != expected:
            raise ValueError(f"bad completion marker: {folder}")
    if waiting:
        return waiting
    required = [
        e1 / x
        for x in (
            "pages.parquet",
            "coverage.json",
            "train.parquet",
            "X.npy",
            "tree_2026/predictions.parquet",
        )
    ]
    required.extend(
        vis / x
        for x in (
            "note_index.parquet",
            "visual_mask.npy",
            "visual_features.npy",
            "white_image.npy",
        )
    )
    for fold in FOLDS:
        required.extend(
            e1 / fold / x
            for x in ("cross/scores.parquet", "dcn/scores.parquet", "vectors/notes.npy")
        )
    for p in required:
        if not p.is_file() or not p.stat().st_size:
            raise ValueError(f"missing or empty input: {p}")
    return []


def busy():
    return bool(
        subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "1",
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        ).strip()
    )


def wait(e1, vis, out, probe=busy, sleep=time.sleep):
    while True:
        pending = prerequisites(e1, vis)
        if pending:
            status(out, "waiting_inputs", pending=pending)
        elif probe():
            status(out, "waiting_gpu1")
        else:
            status(out, "ready")
            return
        sleep(300)


if __name__ == "__main__":
    try:
        wait(E1, VIS, OUT)
        os.execv(sys.executable, [sys.executable, "-u", "multimodal.py", str(OUT)])
    except Exception:
        status(OUT, "blocked", trace=traceback.format_exc())
        raise
