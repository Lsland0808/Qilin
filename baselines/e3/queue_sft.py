import sys, subprocess, os, time, json, traceback, shutil
from pathlib import Path
from prepare_inputs import ROOT, E1
from evaluate_sft import report, readparts
from weights import MODEL, FILES, valid
import queue_g0 as g

OUT = ROOT / "e3-sft/qwen25-3b-sft-v1"
g.OUT = OUT
G0 = ROOT / "e3-g0/qwen25-3b-v1"
VIS = ROOT / "e2-vision/search-qwen2vl-v1"


def run(scene, kind, precision="fp16"):
    d = OUT / f"g1-{scene}" if kind == "g1" else OUT / "g2-search" / kind
    if (d / "selected.json").exists():
        precision = json.loads((d / "selected.json").read_text())["precision"]
    if not (d / precision / "complete").exists():
        g.wait_ready(scene)
        code = subprocess.call(
            [sys.executable, "-u", "train_lora.py", scene, kind, precision]
        )
        if code == 42 and precision == "fp16" and kind == "g1":
            return run(scene, kind, "nf4")
        if code:
            raise RuntimeError((scene, kind, precision, code))
    return d / precision


def main():
    g.frozen(
        OUT / "manifest.json",
        dict(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            weights=FILES,
        ),
    )
    g.stage("verify_weights")
    if not all(valid(MODEL / k, v) for k, v in FILES.items()):
        raise ValueError("weights")
    docs = ["# Phase 2 G1 与 G2\n配对区间包含所有回退请求。"]
    for scene in ["search", "rec"]:
        path = run(scene, "g1")
        if scene == "search":
            search = path
        while not (G0 / scene / "complete").exists():
            if json.loads((G0 / "status.json").read_text())["stage"] == "failed":
                raise RuntimeError("G0 failed")
            g.stage("waiting_G0", scene=scene)
            time.sleep(300)
        docs.append(report(scene, path, "g1"))
        g.atomic(OUT / "Phase2_G1_G2_Report.md", "\n".join(docs))
    val = json.loads((search / "validation.json").read_text())["NDCG@10"]
    zero = json.loads((search / "zero_validation.json").read_text())["NDCG@10"]
    rows = [
        r
        for r in readparts(search / "validation")
        if r["route"] not in ("single", "empty", "budget")
    ]
    legal = sum(r["route"] == "ok" for r in rows) / max(1, len(rows))
    flags = dict(
        validation=val >= zero - 0.002,
        legal=legal >= 0.999,
        vision=(VIS / "vision.done").exists()
        and (VIS / "vision.done").read_text().strip()
        == json.loads((VIS / "manifest.json").read_text())["fingerprint"],
        space=shutil.disk_usage(OUT).free >= 100 * 2**30,
    )
    g.save(OUT / "g2_gate.json", dict(flags=flags, val=val, zero=zero, legal=legal))
    if all(flags.values()):
        paths = {
            k: run("search", k, search.name) for k in ["continued", "project", "gate"]
        }
        chosen = max(
            ["project", "gate"],
            key=lambda k: json.loads((paths[k] / "validation.json").read_text())[
                "NDCG@10"
            ],
        )
        if not (paths[chosen] / "mask.done").exists():
            g.wait_ready("search")
            subprocess.run(
                [sys.executable, "-u", "train_lora.py", "search", chosen, search.name],
                env=dict(os.environ, SFT_MASK="1"),
                check=True,
            )
        for k, d in paths.items():
            docs.append(report("search", d, k, [0.1, 0.3, 0.5] if chosen == k else []))
    else:
        docs.append(f"G2 暂停，检查结果 {flags}")
    g.atomic(OUT / "Phase2_G1_G2_Report.md", "\n".join(docs))
    (OUT / "complete").touch()
    g.stage("completed")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        g.stage("failed", trace=traceback.format_exc())
        raise
