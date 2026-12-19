import json, math, os, subprocess, sys, traceback, time, shutil
from prepare_inputs import ROOT, E1
from weights import MODEL, FILES, valid
import queue_g0 as g
from g3_core import serial, SCENES

OUT = ROOT / "e3-g3/qwen25-3b-v1"
G0 = ROOT / "e3-g0/qwen25-3b-v1"
G1 = ROOT / "e3-sft/qwen25-3b-sft-v1"
COUNTS = {"search": 21270, "rec": 40108}
TEST = {"search": 6192, "rec": 11115}


def read(p):
    return json.loads(p.read_text())


def ready():
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0"
    if shutil.disk_usage(OUT).free < 100 * 2**30:
        raise RuntimeError("free space below 100 GiB")
    while subprocess.check_output(
        ["nvidia-smi", "-i", "0", "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    ).strip():
        g.stage("waiting_GPU0")
        time.sleep(60)


def artifacts(d):
    assert (d / "best/adapter_model.safetensors").stat().st_size > 0
    assert len(read(d / "history.json")) == 2
    for s in SCENES:
        for split in ("validation", "test"):
            m = read(d / s / (split + ".json"))
            assert math.isfinite(m["NDCG@10"]) and m["count"] > 0
            if split == "test":
                assert m["count"] == TEST[s]
        for f in ("generation_summary.csv", "paired_bootstrap.csv"):
            assert (d / s / f).stat().st_size > 0
    assert (d / "report.md").stat().st_size > 0


def verify(kind):
    d = OUT / kind
    assert (d / "complete").is_file()
    artifacts(d)


def run(kind):
    d = OUT / kind
    d.mkdir(exist_ok=True)
    if (d / "complete").exists():
        return
    for mode in ("smoke", "train"):
        if mode == "smoke" and (d / "smoke.done").exists():
            continue
        ready()
        g.stage(mode, kind=kind)
        with (d / "train.log").open("a") as log:
            subprocess.run(
                [sys.executable, "-u", "train_g3.py", kind, mode],
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                pass_fds=(9,),
            )
        if mode == "smoke":
            assert (d / "smoke.done").is_file()
    artifacts(d)
    (d / "complete").touch()


def main():
    g.stage("preflight")
    ready()
    assert all(valid(MODEL / k, h) for k, h in FILES.items())
    inputs = {}
    for s in SCENES:
        h = read(E1[s] / "manifest.json")["hash"]
        assert (E1[s] / "report.done").read_text().strip() == h and (
            G0 / s / "complete"
        ).exists()
        inputs[s] = dict(e1=h, g0=read(G0 / s / "prompt_config.json"))
    g.frozen(
        OUT / "manifest.json",
        dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            inputs=inputs,
            weights=FILES,
            seed=2026,
            epochs=2,
            batch=16,
            lr=1e-4,
            ranks=[8, 4, 4],
        ),
    )
    serial(run, verify)
    g.atomic(
        OUT / "G3_Report.md",
        "\n".join((OUT / k / "report.md").read_text() for k in ("shared", "decoupled")),
    )
    (OUT / "complete").touch()
    g.stage("completed")


if __name__ == "__main__":
    g.OUT = OUT
    try:
        main()
    except BaseException:
        g.stage("failed", trace=traceback.format_exc())
        raise
