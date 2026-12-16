import json
from scene import REC

import numpy as np
import pandas as pd

from evaluate import METRICS, score


def bootstrap(delta, n):
    rng = np.random.default_rng(2026)
    values = []
    for i in range(0, n, 100):
        idx = rng.integers(len(delta), size=(min(100, n - i), len(delta)))
        values.append(delta[idx].mean(1))
    return np.quantile(np.vstack(values), [0.025, 0.975], axis=0)


def report(folder, names, cfg):
    pages = pd.read_parquet(folder / "pages.parquet")
    test = pages[pages.fold.str.startswith("T")]
    val = pages[pages.fold == "E"]
    best = max(["cross", "dcn"], key=lambda k: score(val, val[k])["NDCG@10"].mean())
    cut = val.drop_duplicates("qid").disagreement.quantile([1 / 3, 2 / 3]).values
    group = test.groupby("qid")
    slices = pd.DataFrame(
        dict(
            length=pd.cut(
                group.size(), [0, 10, 30, np.inf], labels=["1-10", "11-30", "31+"]
            ),
            gap=np.searchsorted(cut, group.disagreement.first()),
            cover=group.cover.mean().map(
                lambda x: "none" if x == 0 else "all" if x == 1 else "partial"
            ),
            content=group.note_type.apply(lambda x: ",".join(map(str, sorted(set(x))))),
        )
    )
    scores = {"log": -test.position, "cross": test.cross, "dcn": test.dcn}
    timing = {}
    for name in names:
        res = pd.read_parquet(folder / name / "predictions.parquet")
        if res.candidate_id.tolist() != test.candidate_id.tolist():
            raise ValueError("test alignment")
        scores[name] = res.score
        timing[name] = json.loads((folder / name / "latency.json").read_text())
    for k in test:
        if k.startswith("official_") and test[k].notna().all():
            scores[k] = test[k]
    table = {k: score(test, v) for k, v in scores.items()}
    summary = []
    buckets = []
    for name, m in table.items():
        for scope, part in [("full", m), ("first1000", m[m.index < 1000])]:
            summary.append(
                dict(model=name, scope=scope, count=len(part), **part.mean().to_dict())
            )
        for key in slices:
            for label, sub in m.groupby(slices[key], observed=True):
                buckets.append(
                    dict(
                        model=name,
                        field=key,
                        bucket=label,
                        count=len(sub),
                        **sub.mean().to_dict(),
                    )
                )
    for kind in ["mlp", "attention"]:
        models = [table[k] for k in names if k.startswith(kind)]
        means = pd.DataFrame([m.mean() for m in models])
        for stat, values in [("mean", means.mean()), ("std", means.std(ddof=0))]:
            summary.append(
                dict(model=kind, scope=stat, count=len(models), **values.to_dict())
            )
        table[kind] = sum(models) / len(models)
    pd.DataFrame(summary).to_csv(folder / "summary.csv", index=False)
    pd.DataFrame(buckets).to_csv(folder / "slices.csv", index=False)
    pd.DataFrame(timing).T.to_csv(folder / "latency.csv")
    clustered = []
    users = test.groupby("qid").user.first() if REC else None
    rows = []
    tree = "tree_2026"
    for left, right in [
        (tree, best),
        ("mlp", best),
        ("mlp", tree),
        ("attention", "mlp"),
    ] + [(f"attention_{s}", f"mlp_{s}") for s in cfg["seed"]]:
        delta = (table[left] - table[right]).to_numpy()
        if REC and users.duplicated().any():
            u = users.reindex(table[left].index)
            if u.isna().any():
                raise ValueError("user alignment")
            low, high = cluster_ci(delta, u.to_numpy(), cfg["bootstrap"])
            for k, v, l, h in zip(METRICS, delta.mean(0), low, high):
                clustered.append(
                    dict(model=left, reference=right, metric=k, delta=v, low=l, high=h)
                )
        lo, hi = bootstrap(delta, cfg["bootstrap"])
        for k, v, l, h in zip(METRICS, delta.mean(0), lo, hi):
            rows.append(
                dict(model=left, reference=right, metric=k, delta=v, low=l, high=h)
            )
    pd.DataFrame(rows).to_csv(folder / "paired_bootstrap.csv", index=False)
    ratio = max(
        timing[f"attention_{s}"]["P95"] / timing[f"mlp_{s}"]["P95"] for s in cfg["seed"]
    )
    gain = rows[15]
    ok = (
        gain["delta"] >= cfg["min_gain"]
        and gain["low"] > 0
        and rows[16]["delta"] >= cfg["mrr_floor"]
        and ratio <= cfg["p95_ratio"]
        and all(row["delta"] > 0 for row in rows[20::5])
    )
    lines = [
        "# E1 Search",
        f"测试请求 {len(test.qid.unique())}，候选 {len(test)}。验证集最佳滚动上游为 {best}。",
        f"Attention 相对 MLP 的 NDCG@10 变化为 {gain['delta']:.5f}，95% 区间 [{gain['low']:.5f}, {gain['high']:.5f}]。最差种子 P95 比值 {ratio:.2f}。",
        "H1 达到预设保留标准。" if ok else "H1 未达到全部保留标准。",
        "延迟包含预计算特征的内存读取、单页打分和排序。滚动 DCN 屏蔽累计统计及用户稠密特征。官方基线仅作复算对照，缺少按折 VLM 分数时不做视觉融合。",
        f"分歧按1 减 Spearman 相关系数分桶，验证阈值 {cut.tolist()}。",
        "",
        "|模型|NDCG@10|MRR@10|MAP@10|",
        "|---|---:|---:|---:|",
    ]
    if REC:
        lines[0] = "# E1 Rec"
        if clustered:
            pd.DataFrame(clustered).to_csv(folder / "user_bootstrap.csv", index=False)
    for k, m in table.items():
        if REC and k.startswith("official_"):
            continue
        lines.append(
            "|" + k + "|" + "|".join(f"{x:.5f}" for x in m.mean().iloc[:3]) + "|"
        )
    if REC:
        lines.extend(
            [
                "",
                "## 官方口径复算",
                "",
                "|模型|NDCG@10|MRR@10|MAP@10|",
                "|---|---:|---:|---:|",
            ]
        )
        for k, m in table.items():
            if k.startswith("official_"):
                lines.append(
                    "|"
                    + k
                    + "|"
                    + "|".join(f"{x:.5f}" for x in m.mean().iloc[:3])
                    + "|"
                )
        ref = folder.parents[1] / "e1-search/search-dual-1215"
        if (ref / "summary.csv").exists():
            search = pd.read_csv(ref / "summary.csv")
            lines.extend(
                [
                    "",
                    "## Search 与 Rec 对照",
                    "",
                    "Search H1 未通过，2028 种子的增益为负。Rec 的 DCN 显式屏蔽无逐条时间戳的历史点击列表，保留官方伪 Query。",
                    "",
                    "|模型|Search NDCG@10|Rec NDCG@10|",
                    "|---|---:|---:|",
                ]
            )
            for k in ("cross", "dcn", "tree_2026", "mlp", "attention"):
                x = search[(search.model == k) & search.scope.isin(["full", "mean"])]
                lines.append(
                    f"|{k}|{x.iloc[0]['NDCG@10']:.5f}|{table[k]['NDCG@10'].mean():.5f}|"
                )
            pd.concat(
                [
                    pd.read_csv(ref / "slices.csv").assign(scene="Search"),
                    pd.DataFrame(buckets).assign(scene="Rec"),
                ]
            ).to_csv(folder / "scene_slices.csv", index=False)
    (folder / ("E1_Rec_Report.md" if REC else "E1_Search_Report.md")).write_text(
        "\n\n".join(lines[:5]) + "\n" + "\n".join(lines[5:]) + "\n"
    )


def cluster_ci(delta, users, n):
    _, idx = np.unique(users, return_inverse=True)
    size = np.bincount(idx)
    sums = np.zeros((len(size), delta.shape[1]))
    np.add.at(sums, idx, delta)
    rng = np.random.default_rng(2026)
    samples = []
    for i in range(0, n, 64):
        draw = rng.integers(len(size), size=(min(n - i, 64), len(size)))
        samples.append(sums[draw].sum(1) / size[draw].sum(1)[:, None])
    return np.quantile(np.vstack(samples), [0.025, 0.975], axis=0)
