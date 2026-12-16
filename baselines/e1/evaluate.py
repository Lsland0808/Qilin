import json
from scene import SCENE, REC
from pathlib import Path

import numpy as np
import pandas as pd

METRICS = ["NDCG@10", "MRR@10", "MAP@10", "MRR@100", "MAP@100"]
QRELS = Path(__file__).resolve().parents[2] / f"datasets/{SCENE}.test.qrels.csv"


def metrics(y, n):
    y = np.asarray(y[:100], float)
    rank = np.arange(1, len(y) + 1)
    hit = np.flatnonzero(y)
    ap = y * y.cumsum() / rank
    discount = 1 / np.log2(rank[:10] + 1)
    return [
        np.dot(y[:10], discount)
        / max(1.0, discount[: min(len(discount), int(n))].sum()),
        *[
            v
            for k in (10, 100)
            for v in (
                1 / (1 + hit[0]) if len(hit) and hit[0] < k else 0,
                ap[:k].sum() / max(1, min(n, k)),
            )
        ],
    ]


def score(df, scores):
    if not np.isfinite(scores).all():
        raise ValueError("nonfinite scores")
    ordered = df.assign(score=np.asarray(scores)).sort_values(
        ["qid", "score", "idx"], ascending=[True, False, True]
    )
    return pd.DataFrame(
        [[q, *metrics(g.y.to_numpy(), g.n.iloc[0])] for q, g in ordered.groupby("qid")],
        columns=["qid", *METRICS],
    ).set_index("qid")


def align(df, csv):
    other = pd.read_csv(csv)
    for frame in [df, other]:
        frame["occ"] = frame.groupby(["qid", "pid"]).cumcount()
    keys = ["qid", "pid", "occ"]
    merged = df[keys].merge(other, on=keys, how="left", validate="1:1")
    if len(df) != len(other) or not np.isfinite(merged.score).all():
        raise ValueError(f"coverage {csv}")
    return merged.score.to_numpy()


def audit(test, root, out):
    results = {}
    for model, run in [
        ("cross", "v100-20261208"),
        ("dcn", "v100-recovery-20261209"),
        ("vlm7b", "v100-recovery-20261209"),
    ]:
        directory = root / run / (model + "-" + SCENE)
        if model == "vlm7b" and (REC or not (directory / "complete").exists()):
            continue
        if not (directory / "complete").exists():
            raise ValueError(directory)
        expected = json.loads((directory / "metrics.json").read_text())
        f = directory / "evaluation/rerank_results.csv"
        pred = align(test, f)
        # Preserve file order on ties in the original scorer.
        raw = pd.read_csv(f)
        truth = pd.read_csv(QRELS)
        raw["idx"] = np.arange(len(raw))
        raw["y"] = (
            pd.MultiIndex.from_frame(raw[["qid", "pid"]])
            .isin(pd.MultiIndex.from_frame(truth))
            .astype(int)
        )
        raw["n"] = raw.qid.map(truth.groupby("qid").size())
        m = score(raw, raw.score)
        for key, part in [("evaluated", m), ("first_1000", m[m.index < 1000])]:
            for col in METRICS[1:]:
                if abs(part[col].mean() - expected[key][col]) > 1e-8:
                    raise ValueError((model, col, key))
        results[model] = m.mean().to_dict()
        test["official_" + model] = pred
        print("AUDIT", model, results[model], flush=True)
    return results
