from multitask import score, bootstrap, METRICS, save, OUT, E1, stage
import pandas as pd
import numpy as np

GRID = [0, 0.05, 0.1, 0.2, 0.5]
AUX = ["engage", "collect", "like", "share", "comment", "dwell", "normalized"]


def sigmoid(x):
    return 1 / (1 + np.exp(-np.clip(x, -35, 35)))


def calibrate(z, y):
    x = np.column_stack([np.ones(len(z)), z])
    w = np.zeros(2)
    for i in range(30):
        p = sigmoid(x @ w)
        h = (x.T * (p * (1 - p))) @ x + np.eye(2) * 1e-5
        delta = np.linalg.solve(h, x.T @ (p - y))
        w -= delta
        if np.linalg.norm(delta) < 1e-7:
            break
    if not np.isfinite(w).all() or w[1] <= 0:
        raise ValueError("non-monotone calibration")
    return w


def top(d, z):
    return (
        d.assign(value=z)
        .sort_values(["qid", "value", "idx"], ascending=[True, False, True])
        .groupby("qid")
        .head(10)
    )


def indicators(d, z):
    g = top(d, z).groupby("qid")
    out = g[AUX].sum(min_count=1)
    for k in AUX:
        out[k + "_observed"] = g[k].count()
    out["types"] = g.note_type.nunique()
    return out


def combine(p, w, a, b):
    click = sigmoid(w[0] + w[1] * p.score.to_numpy())
    return click + a * p.p_engage.to_numpy() + b * click * p.p_dwell.to_numpy()


def tune(d, p):
    cal = d.qid.isin(
        np.random.default_rng(2026).permutation(d.qid.unique())[::2]
    ).to_numpy()
    w = calibrate(p.score.to_numpy()[cal], d.y.to_numpy()[cal])
    sel = d[~cal]
    pv = p[~cal]
    z = pv.score.values
    base = score(sel, z).mean()
    labels = ["engage", "normalized"]
    ref = indicators(sel, z)[labels].mean()
    pick = dict(alpha=0, beta=0, gain=0.0, intercept=w[0], slope=w[1])
    for a in GRID:
        for b in GRID:
            if not (a or b):
                continue
            fused = combine(pv, w, a, b)
            diff = score(sel, fused).mean() - base
            if diff["NDCG@10"] < -0.002 or diff["MRR@10"] < -0.001:
                continue
            gain = (indicators(sel, fused)[labels].mean() / ref - 1).mean()
            if np.isfinite(gain) and gain > pick["gain"]:
                pick.update(alpha=a, beta=b, gain=gain)
    return pick


def load(folder, scene, split, d):
    p = pd.read_parquet(folder / f"{scene}-{split}.parquet")
    assert p.candidate_id.tolist() == d.candidate_id.tolist()
    return p


def evaluate_mt(data, root, names):
    scene = data.scene
    d = data.frame["test"]
    val = data.frame["val"]
    prefix = "MT-S" if scene == "search" else "MT-R"
    baseline = pd.read_parquet(E1[scene] / "tree_2026/predictions.parquet").set_index(
        "candidate_id", verify_integrity=True
    )
    predictions = {(prefix + "0", 0): baseline.score.loc[d.candidate_id].values}
    weights = []
    for name, seed in names:
        folder = root / f"{name}-{seed}"
        p = load(folder, scene, "test", d)
        predictions[name, seed] = p.score.values
        if name.endswith("4") or name == prefix + ("6" if scene == "search" else "7"):
            vp = load(folder, scene, "val", val)
            pick = tune(val, vp)
            a, b = pick["alpha"], pick["beta"]
            key = prefix + "5" if name.endswith("4") else name
            weights.append(dict(model=key, seed=seed, **pick))
            z = combine(p, [pick["intercept"], pick["slope"]], a, b)
            if key == name:
                predictions[name + "-click", seed] = p.score.values
            predictions[key, seed] = z
            p.assign(fused=z).to_parquet(folder / "fusion.parquet", index=False)
    pd.DataFrame(weights).to_csv(root / "fusion_weights.csv", index=False)
    summarize(d, predictions, root, prefix + "1", False)


def summarize(d, predictions, root, ref, joint):
    tables = {}
    summary = []
    slices = []
    pairs = []
    group = d.groupby("qid")
    cuts = pd.DataFrame(
        dict(
            length=pd.cut(group.size(), [0, 10, 30, np.inf]),
            type=group.note_type.apply(lambda a: ",".join(sorted(set(map(str, a))))),
            missing=pd.cut(1 - group.cover.mean(), [-1, 0, 0.25, 0.5, 0.75, 1]),
            disagreement=pd.cut(
                group.disagreement.first(), [-np.inf, 0.25, 0.75, np.inf]
            ),
        )
    )
    if "hist_len" in d:
        cuts["history"] = pd.cut(group.hist_len.first(), [-1, 0, 3, 6, 10])
    for (name, seed), z in predictions.items():
        table = score(d, z).join(indicators(d, z))
        summary.append(dict(model=name, seed=seed, **table.mean().to_dict()))
        tables.setdefault(name, []).append(table)
    means = {}
    for name, values in tables.items():
        mean = pd.concat(values).groupby(level=0).mean()
        means[name] = mean
        summary.append(dict(model=name, seed="mean", **mean.mean().to_dict()))
        summary.append(
            dict(
                model=name,
                seed="std",
                **pd.DataFrame([t.mean() for t in values]).std(ddof=0).to_dict(),
            )
        )
        for key in cuts:
            for label, g in mean.groupby(cuts[key], observed=True, dropna=False):
                slices.append(
                    dict(
                        model=name,
                        slice=key,
                        bucket=str(label),
                        requests=len(g),
                        **g.mean().to_dict(),
                    )
                )
    for name, table in means.items():
        reference = "J5-control" if name == "J5" else ref
        refs = {reference}
        if name.endswith("5") and not joint:
            refs.add(name[:-1] + "4")
        for other in refs - {name}:
            delta = (table - means[other])[METRICS]
            lo, hi = bootstrap(delta.values, 10000)
            for k, a, b in zip(METRICS, lo, hi):
                pairs.append(
                    dict(
                        model=name,
                        reference=other,
                        metric=k,
                        delta=delta[k].mean(),
                        low=a,
                        high=b,
                    )
                )
    root.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(summary).to_csv(
        root / ("joint_summary.csv" if joint else "multitask_summary.csv"), index=False
    )
    pd.DataFrame(slices).to_csv(root / "slices.csv", index=False)
    pd.DataFrame(pairs).to_csv(root / "paired_bootstrap.csv", index=False)
    if joint:
        pd.DataFrame(pairs).query("metric=='NDCG@10'").to_csv(
            root / "negative_transfer.csv", index=False
        )
