import gc, json, os, sys, time, traceback, subprocess
import pandas as pd
import numpy as np
import torch
from audit_multitask import OUT, ROOT, E1, audit, FOLDS
from multitask import save, Dataset, fit, bank, stage, space
from evaluate_multitask import evaluate_mt
from joint_scene import joint

SEEDS = [2026, 2027, 2028]


def load(scene):
    path = OUT / "audit" / scene / "data.parquet"
    if path.exists():
        return pd.read_parquet(path)
    stage("audit", scene=scene)
    space()
    d = audit(scene)
    return d


def history(d, scene):
    train = pd.read_parquet(E1[scene] / "train.parquet")
    clicks = train[train.y.eq(1)].sort_values("end")
    users = {u: g.end.values for u, g in clicks.groupby("user")}
    first = d.drop_duplicates("qid")
    counts = {
        q: min(10, int(users[u].searchsorted(t))) if u in users else 0
        for q, u, t in zip(first.qid, first.user, first.start)
    }
    d["hist_len"] = d.qid.map(counts)
    return d


def run(scene, d):
    search = scene == "search"
    root = OUT / scene
    root.mkdir(exist_ok=True)
    x = np.load(E1[scene] / "X.npy")
    assert np.array_equal(
        d.candidate_id,
        pd.read_parquet(
            E1[scene] / "pages.parquet", columns=["candidate_id"]
        ).candidate_id,
    )
    x = np.delete(x, [4, 9], axis=1)
    data = Dataset(scene, d, x, d.fold.isin(FOLDS), d.fold.eq("E"), bank(scene))
    prefix = "MT-S" if search else "MT-R"
    configs = {
        1: (search, None, None),
        2: (search, 2, None),
        3: (search, None, 3),
        4: (search, 2, 3),
        6: (True, 2, 4 if search else 3),
    }
    if not search:
        configs[7] = (False, 2, 4)
    for col in ["engage", "normalized", "duration_norm"]:
        if not d.loc[d.fold.isin(FOLDS), col].notna().any():
            raise ValueError("unobserved " + col)
    fit(root / "smoke", [data], 2026, "MT", True, (2, 3), smoke=True)
    names = []
    for seed in SEEDS:
        for k, (vis, e, t) in configs.items():
            name = prefix + str(k)
            names.append((name, seed))
            fit(root / f"{name}-{seed}", [data], seed, "MT", vis, (e, t))
    stage("fusion", scene=scene)
    evaluate_mt(data, root, names)
    (root / "complete").touch()


def report():
    text = [
        "# Phase 1 多目标与场景迁移",
        "互动按已记录曝光建模。停留只统计点击后正记录，Top 10 回放按请求求和并报告观测数，不推断线上收益。J0–J4 为严格共同窗口，J5 与独立的完整 Search 对照比较。",
    ]
    for scene in ["search", "rec"]:
        for location, file in [
            (OUT / scene, "multitask_summary"),
            (OUT / "joint" / scene, "joint_summary"),
        ]:
            frame = pd.read_csv(location / (file + ".csv"))
            means = frame[frame.seed.eq("mean")]
            text.extend(
                [
                    f"## {scene} {file}",
                    "\n```",
                    means[
                        ["model", "NDCG@10", "MRR@10", "MAP@10", "engage", "normalized"]
                    ].to_string(index=False),
                    "\n```",
                ]
            )
            pairs = pd.read_csv(location / "paired_bootstrap.csv")
            for _, p in pairs[pairs.metric.eq("NDCG@10")].iterrows():
                label = "提升" if p.low > 0 else "退化" if p.high < 0 else "区间覆盖零"
                text.append(
                    f"- {p.model} 对 {p.reference} {label}，差值 {p.delta:+.5f}，95% 区间 [{p.low:.5f}, {p.high:.5f}]。"
                )
        for file in [
            E1[scene] / "summary.csv",
            ROOT / f"e2-{scene}/{scene}-mm-v1/summary.csv",
        ]:
            frame = pd.read_csv(file)
            choice = (
                frame.scope.eq("full")
                if "scope" in frame
                else frame.seed.astype(str).isin(["E1", "mean"])
            )
            text.extend(
                [
                    f"### {scene} {file.parent.name} H1/H2 对照",
                    "\n```",
                    frame[choice][["model", "NDCG@10", "MRR@10", "MAP@10"]].to_string(
                        index=False
                    ),
                    "\n```",
                ]
            )
    (OUT / "Phase1_Final_Report.md").write_text("\n\n".join(text))
    (OUT / "label_audit.md").write_text(
        "\n".join((OUT / "audit" / s / "label_audit.md").read_text() for s in E1)
    )


def main():
    manifest = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        inputs={
            s: json.loads((r / "manifest.json").read_text())["hash"]
            for s, r in E1.items()
        },
        vision={
            s: (ROOT / f"e2-vision/{s}-qwen2vl-v1/vision.done").read_text() for s in E1
        },
        seeds=SEEDS,
    )
    f = OUT / "manifest.json"
    if f.exists():
        assert json.loads(f.read_text()) == manifest
    save(f, manifest)
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0" and torch.cuda.device_count() == 1
    frames = []
    for scene in E1:
        d = history(load(scene), scene)
        frames.append(d)
        if not (OUT / scene / "complete").exists():
            run(scene, d)
        gc.collect()
        torch.cuda.empty_cache()
    stage("joint")
    joint(frames, SEEDS)
    report()
    (OUT / "complete").touch()
    stage("completed")


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        stage("failed", trace=traceback.format_exc())
        raise
