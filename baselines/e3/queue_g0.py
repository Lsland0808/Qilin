import json, os, time, hashlib, subprocess, traceback, sys, gc
from pathlib import Path
import numpy as np
from prepare_inputs import ROOT, E1, prepare, sample
from fallback import restore
from weights import REV, MODEL, FILES, valid
from prompt import CFG, SYSTEM
from g0_report import make_report

OUT = ROOT / "e3-g0/qwen25-3b-v1"
MODES = ["main", "no_rank", "permute", "free"]


def atomic(path, text):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def save(path, info):
    atomic(path, json.dumps(info, indent=2, ensure_ascii=False))


def frozen(path, obj):
    if path.exists() and json.loads(path.read_text()) != obj:
        raise RuntimeError(f"changed inputs {path}")
    save(path, obj)


def stage(name, **details):
    d = dict(stage=name, time=time.time(), **details)
    print(time.ctime(), d, flush=True)
    save(OUT / "status.json", d)


def wait_ready(scene):
    root = E1[scene]
    while True:
        info = json.loads((root / "status.json").read_text())
        if info["state"] == "failed":
            raise RuntimeError(info)
        if info["state"] == "completed" and (root / "report.done").is_file():
            assert (root / "report.done").read_text().strip() == json.loads(
                (root / "manifest.json").read_text()
            )["hash"]
            break
        stage("waiting_E1", scene=scene)
        time.sleep(300)
    while subprocess.check_output(
        ["nvidia-smi", "-i", "1", "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    ).strip():
        stage("waiting_GPU1", scene=scene)
        time.sleep(60)


def check_record(r, p):
    n = len(p["pid"])
    assert r["qid"] == p["qid"] and sorted(r["display"]) == list(range(n))
    assert sorted(r["order"]) == list(range(n)) and np.isfinite(r["latency_ms"])
    assert r["route"] in [
        "ok",
        "single",
        "empty",
        "oom",
        "budget",
        "timeout",
        "duplicate",
        "range",
        "incomplete",
        "format",
    ]
    if r["route"] == "ok":
        assert restore(r["raw"], r["display"], p["up"]) == (r["order"], "ok")
    else:
        assert r["order"] == p["up"]


def checksum(rows):
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def run_parts(engine, folder, mode, pages, notes, timeout, fingerprint):
    folder.mkdir(exist_ok=True)
    records = []
    for start in range(0, len(pages), CFG["per_shard"]):
        part = pages[start : start + CFG["per_shard"]]
        path = folder / f"part-{start:06}.json"
        signature = hashlib.sha256(
            json.dumps(
                [fingerprint, mode, timeout, [(p["qid"], p["instances"]) for p in part]]
            ).encode()
        ).hexdigest()
        rows = None
        if path.exists():
            try:
                obj = json.loads(path.read_text())
                assert obj["hash"] == signature and len(obj["rows"]) == len(part)
                assert obj["checksum"] == checksum(obj["rows"])
                for r, p in zip(obj["rows"], part):
                    check_record(r, p)
                rows = obj["rows"]
            except (ValueError, KeyError, TypeError, AssertionError, IndexError):
                print("invalid shard", path, flush=True)
        if rows is None:
            rows = []
            for p in part:
                r = engine.run(p, notes, mode, timeout)
                check_record(r, p)
                rows.append(r)
            save(path, dict(hash=signature, rows=rows, checksum=checksum(rows)))
        records.extend(rows)
        stage(
            folder.name,
            scene=folder.parent.name,
            done=len(records),
            total=len(pages),
            valid=sum(r["route"] == "ok" for r in rows),
            shard_seconds=round(sum(r["latency_ms"] for r in rows) / 1000, 3),
        )
    return records


def scene_job(scene):
    folder = OUT / scene
    folder.mkdir(exist_ok=True)
    stage("prepare", scene=scene)
    val, test, notes, frame, meta = prepare(scene)
    frozen(folder / "inputs.json", meta)
    print(meta, flush=True)
    import torch
    from inference import Engine

    assert os.environ["CUDA_VISIBLE_DEVICES"] == "1" and torch.cuda.device_count() == 1
    backend = "sdpa"
    if (folder / "prompt_config.json").exists():
        backend = json.loads((folder / "prompt_config.json").read_text())["backend"]
    stage("load", scene=scene)
    engine = Engine(backend)
    # Exercise the actual attention kernel before freezing a backend.
    try:
        engine.run(val[0], notes, "main", 60)
    except RuntimeError as exc:
        if backend != "sdpa" or not any(
            word in str(exc).lower()
            for word in ["kernel", "sdpa", "attention", "not implemented"]
        ):
            raise
        backend = "eager"
    if backend == "eager" and engine.model.config._attn_implementation != "eager":
        del engine
        gc.collect()
        torch.cuda.empty_cache()
        engine = Engine(backend)
    fp = meta["input_hash"] + backend
    subset = sample(val, 232)
    for phase, part in [("smoke", subset[:32]), ("budget", subset[32:])]:
        rows = run_parts(engine, folder / phase, "main", part, notes, 60, fp)
        if any(r["route"] not in ("ok", "budget", "single", "empty") for r in rows):
            raise RuntimeError("C4 failure " + phase)
        times = [r["latency_ms"] for r in rows if r["route"] == "ok"]
        assert times
        save(
            folder / phase / "stats.json",
            dict(
                requests=len(part),
                valid=len(times),
                p50_ms=float(np.median(times)),
                p99_ms=float(np.percentile(times, 99)),
                peak_mib=torch.cuda.max_memory_allocated() / 2**20,
            ),
        )
    limit = float(np.clip(np.percentile(times, 99) * 3 / 1000, 10, 60))
    frozen(
        folder / "prompt_config.json",
        dict(**meta, config=CFG, backend=backend, timeout_s=limit, system=SYSTEM),
    )
    print(
        "C4 passed",
        scene,
        "timeout",
        limit,
        "p99_ms",
        np.percentile(times, 99),
        flush=True,
    )
    results = {}
    for mode in MODES:
        part = test if mode == "main" else sample(test, 200 if mode == "free" else 500)
        results[mode] = run_parts(engine, folder / mode, mode, part, notes, limit, fp)
    del engine
    gc.collect()
    torch.cuda.empty_cache()
    stage("report", scene=scene)
    make_report(scene, folder, frame, test, results, meta)
    (folder / "complete").touch()


def main():
    OUT.mkdir(exist_ok=True, parents=True)
    manifest = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        revision=REV,
        files=FILES,
        config=CFG,
        prompt_sha=hashlib.sha256(Path("prompt.py").read_bytes()).hexdigest(),
    )
    frozen(OUT / "manifest.json", manifest)
    stage("weights")
    if not all((MODEL / k).is_file() and valid(MODEL / k, v) for k, v in FILES.items()):
        subprocess.run([sys.executable, "-u", "weights.py"], check=True)
    reports = []
    for scene in ("search", "rec"):
        wait_ready(scene)
        subprocess.run([sys.executable, "-u", "queue_g0.py", scene], check=True)
        reports.append((OUT / scene / "E3_G0_Report.md").read_text())
        atomic(
            OUT / "E3_G0_Report.md", "# E3 G0 零样本约束生成\n\n" + "\n".join(reports)
        )
    (OUT / "complete").touch()
    stage("completed")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        scene_job(sys.argv[1])
    else:
        try:
            main()
        except BaseException:
            stage("failed", trace=traceback.format_exc())
            raise
