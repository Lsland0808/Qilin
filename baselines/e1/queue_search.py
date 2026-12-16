from concurrent.futures import ThreadPoolExecutor
import hashlib
import shutil
from scene import SCENE, REC
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

from build_features import build
from prepare_candidates import prepare
from report import report

out = Path(sys.argv[1])
data = Path(os.environ["QILIN_DATASETS"])
root = Path(os.environ["QILIN_RUN_ROOT"])
cfg = json.loads(Path("configs/search.json").read_text())
sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
current = "preflight"
worker = os.getenv("E1_WORKER")


def save(path, obj):
    import threading

    tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def state(status, **extra):
    print(time.ctime(), current, status, extra, flush=True)
    save(
        out / ("status.json" if worker is None else f"gpu{worker}.json"),
        dict(stage=current, state=status, commit=sha, time=time.time(), **extra),
    )


def signature():
    digest = hashlib.sha256(json.dumps([cfg, sha]).encode())
    paths = [Path(f"../../datasets/{SCENE}.test.qrels.csv")]
    for split in [SCENE + "_train", SCENE + "_test", "notes", "user_feat"]:
        paths.extend(sorted((data / split).glob("*.parquet")))
    paths.extend(
        sorted((Path(os.environ["QILIN_MODELS"]) / "bert-base-chinese").glob("*"))
    )
    for model, run in [
        ("cross", "v100-20261208"),
        ("dcn", "v100-recovery-20261209"),
        ("vlm7b", "v100-recovery-20261209"),
    ]:
        paths.extend(
            (root / run / (model + "-" + SCENE)).glob("evaluation/rerank_results.csv")
        )
    for p in paths:
        if not p.is_file():
            continue
        digest.update(str(p).encode())
        with p.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 << 20), b""):
                digest.update(chunk)
    return digest.hexdigest()


def stage(key, task, outputs):
    global current
    current = key
    marker = out / (key + ".done")
    if (
        marker.exists()
        and marker.read_text() == identity
        and all(p.is_file() and p.stat().st_size for p in outputs)
    ):
        state("reused")
        return
    state("running")
    if REC and shutil.disk_usage(out).free < 100 * 2**30:
        raise RuntimeError("paused: free space below 100 GiB")
    start = time.monotonic()
    task()
    for p in outputs:
        if not p.is_file() or not p.stat().st_size:
            raise ValueError(p)
    marker.write_text(identity)
    state("passed", seconds=time.monotonic() - start)


def launch(log, args, precision="no"):
    with log.open("a") as f:
        subprocess.run(
            [sys.executable, "-u", *args],
            stdout=f,
            stderr=subprocess.STDOUT,
            env=dict(
                os.environ,
                ACCELERATE_MIXED_PRECISION=precision,
                **(
                    {"CUDA_VISIBLE_DEVICES": str(int(args[2].startswith("attention")))}
                    if REC and args[0] == "train.py"
                    else {}
                ),
            ),
            check=True,
        )


def upstream(fold):
    path = out / fold
    path.mkdir(exist_ok=True)
    for model in (
        ["cross", "dpr", "dcn"]
        if fold.startswith("smoke")
        else ["cross", "dpr", "vectors", "dcn"]
    ):

        def execute():
            dest = path / model
            if dest.exists():
                dest.rename(path / (model + ".previous." + str(time.time_ns())))
            launch(
                path / (model + ".log"),
                ["rolling_scores.py", str(out), fold, model],
                "fp16" if model in ("cross", "dpr") else "no",
            )

        suffixes = {
            "cross": ["scores.parquet"],
            "dpr": ["checkpoint/config.json"],
            "vectors": ["notes.npy", SCENE + "_train.npy", SCENE + "_test.npy"],
            "dcn": ["scores.parquet"],
        }
        stage(fold + "-" + model, execute, [path / model / s for s in suffixes[model]])


def rerank(smoke):
    folder = out / "smoke" if smoke else out
    params = cfg.copy()
    if smoke:
        params.update(epochs=2, trees=5, seed=[2026], bootstrap=30)
    prefix = "smoke-" if smoke else ""
    stage(
        prefix + "features",
        lambda: build(out, data, folder, smoke),
        [folder / "pages.parquet", folder / "X.npy"],
    )
    names = ["tree_2026"] + [
        f"{kind}_{s}" for s in params["seed"] for kind in ["mlp", "attention"]
    ]

    def fit(name):
        stage(
            prefix + name,
            lambda: launch(
                folder / (name + ".log"),
                ["train.py", str(folder), name, json.dumps(params)],
            ),
            [folder / name / "predictions.parquet", folder / name / "latency.json"],
        )

    if REC and not smoke:
        fit(names[0])
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(fit, names[1:]))
    else:
        for name in names:
            fit(name)
    stage(
        prefix + "report",
        lambda: report(folder, names, params),
        [
            folder / k
            for k in [
                "summary.csv",
                "latency.csv",
                "slices.csv",
                "paired_bootstrap.csv",
                "E1_Rec_Report.md" if REC else "E1_Search_Report.md",
            ]
        ],
    )


def fold_groups(folds):
    order = [key for key in folds if key != "smoke"]
    return [
        [f for f in order if f in group]
        for group in (("B", "D", "T2"), ("C", "E", "T1"))
    ]


def run_group(gpu, folds):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), E1_WORKER=str(gpu))
    subprocess.run(
        [sys.executable, "-u", __file__, str(out), *folds], env=env, check=True
    )


if __name__ == "__main__":
    try:
        state("running")
        if worker is not None:
            metadata = json.loads((out / "manifest.json").read_text())
            if metadata["commit"] != sha:
                raise RuntimeError("worker commit mismatch")
            identity = metadata["hash"]
            for fold in sys.argv[2:]:
                upstream(fold)
            state("completed")
            sys.exit(0)
        identity = signature()
        manifest = out / "manifest.json"
        if manifest.exists() and json.loads(manifest.read_text())["hash"] != identity:
            raise ValueError("changed code/inputs, use new run ID")
        save(manifest, dict(config=cfg, commit=sha, hash=identity))
        stage(
            "coverage",
            lambda: prepare(out, data, root, cfg),
            [out / k for k in ["coverage.json", "train.parquet", "test.parquet"]],
        )
        current = "gpu"
        import torch

        dual = os.getenv("E1_DUAL") == "1"
        if not torch.cuda.is_available() or (dual and torch.cuda.device_count() != 2):
            raise RuntimeError("CUDA unavailable")
        if subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                "0,1" if dual else "0",
                "--query-compute-apps=pid",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip():
            raise RuntimeError("GPU busy")
        if REC:
            current = "dual-smoke"
            state("running")
            with ThreadPoolExecutor(2) as pool:
                list(pool.map(run_group, [0, 1], [["smoke"], ["smokeC"]]))
        else:
            upstream("smoke")
        rerank(True)
        folds = json.loads((out / "coverage.json").read_text())["folds"]
        if dual:
            current = "parallel-upstream"
            groups = fold_groups(folds)
            state("running", groups=groups)
            with ThreadPoolExecutor(max_workers=2) as pool:
                futures = [
                    pool.submit(run_group, i, group) for i, group in enumerate(groups)
                ]
                for future in futures:
                    future.result()
            os.environ["CUDA_VISIBLE_DEVICES"] = "0"
        else:
            for f in folds:
                if f != "smoke":
                    upstream(f)
        rerank(False)
        state("completed")
    except (Exception, KeyboardInterrupt) as exc:
        state("failed", reason=str(exc))
        traceback.print_exc()
        sys.exit(1)
