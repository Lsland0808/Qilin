import json
import numpy as np
import pandas as pd
from prepare_inputs import E1, E2, ROOT, score, bootstrap
from g0_report import make_report
from queue_g0 import save


def readparts(path):
    return [
        r
        for f in sorted(path.glob("part-*.json"))
        for r in json.loads(f.read_text())["rows"]
    ]


def table(frame, rows):
    assert [r["qid"] for r in rows] == frame.qid.unique().tolist()
    return score(frame, np.concatenate([-np.argsort(r["order"]) for r in rows]))


def report(scene, d, kind, extra=(), *, references=None):
    from pathlib import Path

    df = pd.read_parquet(E1[scene] / "pages.parquet")
    test = df[df.fold.isin(["T1", "T2"])].sort_values(["qid", "idx"])
    results = {"main": readparts(d / "test")}
    for rate in extra:
        results[f"mask-{rate}"] = readparts(d / f"mask-{rate}")
    pages = []
    from prepare_inputs import histories, recent

    users = histories(pd.read_parquet(E1[scene] / "train.parquet"))
    for q, g in test.groupby("qid"):
        p = g.iloc[0]
        pages.append(
            dict(
                qid=int(q),
                instances=g.candidate_id.tolist(),
                hist=recent(users, p.user, p.start),
            )
        )
    config = json.loads((d / "config.json").read_text())
    make_report(scene, d, test, pages, results, config["g0"])
    tag = kind if references is not None else "G1" if kind == "g1" else "G2-" + kind
    for file in ["summary", "paired_bootstrap"]:
        path = d / (file + ".csv")
        path.write_text(path.read_text().replace("G0-4", tag))
    (d / "E3_G0_Report.md").unlink()
    paired = pd.read_csv(d / "paired_bootstrap.csv")
    summary = pd.read_csv(d / "summary.csv")
    primary = table(test, results["main"])
    refs = {"G0": ROOT / "e3-g0/qwen25-3b-v1" / scene / "main"}
    if references is not None:
        refs.update(references)
    elif kind != "g1":
        refs.update(
            G1=d.parents[2] / "g1-search" / d.name / "test",
            continued=d.parents[1] / "continued" / d.name / "test",
        )
    for name, path in refs.items():
        if not (path.parent / "complete").exists() and name == "G0":
            continue
        ref = table(test, readparts(path))
        summary.loc[len(summary)] = dict(
            model=name, scope="full", count=len(ref), **ref.mean().to_dict()
        )
        delta = (primary - ref).values
        low, high = bootstrap(delta, 10000)
        for m, x, l, h in zip(primary.columns, delta.mean(0), low, high):
            paired.loc[len(paired)] = dict(
                model=tag,
                reference=name,
                count=len(ref),
                metric=m,
                delta=x,
                low=l,
                high=h,
            )
    summary.to_csv(d / "generation_summary.csv", index=False)
    paired.to_csv(d / "paired_bootstrap.csv", index=False)
    return (
        f"## {scene} {tag}\n\n```\n"
        + summary[summary.scope == "full"].to_string(index=False)
        + "\n"
        + paired[paired.metric == "NDCG@10"].to_string(index=False)
        + "\n```\n"
    )
