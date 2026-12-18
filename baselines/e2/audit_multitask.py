from pathlib import Path
import json
import pandas as pd
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc

ROOT = Path("/root/lixuanlin/project1/runs")
DATA = Path("/root/lixuanlin/data/qilin/datasets")
E1 = {"search": ROOT / "e1-search/search-dual-1215", "rec": ROOT / "e1-rec/rec-dual-v1"}
OUT = ROOT / "e2-mt/mt-joint-v1"
EVENTS = ["like", "collect", "comment", "share"]
FOLDS = list("BCD")


def raw(scene, split, queries):
    name = "recommendation" if scene == "rec" else "search"
    detail = scene + "_result_details_with_idx"
    frames = []
    offset = 0
    for path in sorted((DATA / f"{name}_{split}").glob("*.parquet")):
        for batch in pq.ParquetFile(path).iter_batches(2048, columns=[detail]):
            arr = batch.column(0)
            data = pc.list_flatten(arr)
            d = pd.DataFrame(
                {
                    k: data.field(k).to_numpy(zero_copy_only=False)
                    for k in ["note_idx", "position", "click", "page_time", *EVENTS]
                }
            )
            d["original_qid"] = offset + pc.list_parent_indices(arr).to_numpy()
            offset += len(arr)
            frames.append(d[d.original_qid.isin(queries)])
    d = pd.concat(frames, ignore_index=True).rename(
        columns={"note_idx": "pid", "click": "logged"}
    )
    d = d.sort_values(["original_qid", "position"], kind="stable")
    d["occurrence"] = d.groupby(["original_qid", "pid"]).cumcount()
    d["source"] = split
    return d


def targets(d):
    a = d[EVENTS]
    if not a.isin([0, 1]).where(a.notna(), True).all().all():
        raise ValueError("interaction not binary")
    d["engage"] = a.max(axis=1).where(a.notna().all(axis=1) | a.eq(1).any(axis=1))
    d["dwell"] = d.page_time.where(
        d.logged.eq(1) & d.page_time.gt(0) & np.isfinite(d.page_time)
    )
    fit = d.fold.isin(FOLDS)
    video = d.note_type.eq(2) & d.video_duration.gt(0)
    bins = np.unique(
        d.loc[fit & video, "video_duration"].quantile([0.25, 0.5, 0.75]).dropna()
    )
    d["duration_group"] = np.where(
        video, np.searchsorted(bins, d.video_duration) + 1, 0
    )
    for col, keys in [
        ("normalized", ["note_type"]),
        ("duration_norm", ["note_type", "duration_group"]),
    ]:
        d[col] = np.nan
        for _, g in d.groupby(keys, dropna=False):
            values = np.sort(g.loc[fit.loc[g.index], "dwell"].dropna().to_numpy())
            if len(values):
                x = g.dwell.dropna()
                d.loc[x.index, col] = np.searchsorted(values, x, side="right") / len(
                    values
                )
    return d


def audit(scene):
    dest = OUT / "audit" / scene
    dest.mkdir(parents=True, exist_ok=True)
    pages = (
        pd.read_parquet(E1[scene] / "pages.parquet")
        .sort_values(["qid", "idx"])
        .reset_index(drop=True)
    )
    pages["source"] = np.where(pages.fold.str.startswith("T"), "test", "train")
    pages["occurrence"] = pages.groupby(["source", "original_qid", "pid"]).cumcount()
    details = pd.concat(
        [raw(scene, k, set(g.original_qid)) for k, g in pages.groupby("source")]
    )
    d = pages.merge(
        details,
        on=["source", "original_qid", "pid", "occurrence"],
        how="left",
        validate="1:1",
        suffixes=("", "_detail"),
    )
    assert (
        np.array_equal(d.candidate_id, pages.candidate_id) and d.candidate_id.is_unique
    )
    assert np.array_equal(d.position, d.position_detail) and np.array_equal(
        d.y[d.source == "train"], d.logged[d.source == "train"]
    )
    wanted = d.pid.unique()
    chunks = []
    for file in sorted((DATA / "notes").glob("*.parquet")):
        for b in pq.ParquetFile(file).iter_batches(
            65536, columns=["note_idx", "video_duration"]
        ):
            f = b.to_pandas()
            chunks.append(f[f.note_idx.isin(wanted)])
    d["video_duration"] = d.pid.map(
        pd.concat(chunks).set_index("note_idx", verify_integrity=True).video_duration
    )
    d = targets(d)
    rows = []
    for (fold, typ, clk), g in d.groupby(["fold", "note_type", "logged"], dropna=False):
        for col in EVENTS + ["engage", "page_time"]:
            x = g[col]
            rows.append(
                dict(
                    fold=fold,
                    note_type=typ,
                    clicked=clk,
                    field=col,
                    n=len(g),
                    missing=x.isna().sum(),
                    zero=x.eq(0).sum(),
                    negative=x.lt(0).sum(),
                    positive=x.gt(0).sum(),
                    rate=x.gt(0).sum() / max(1, x.count()),
                    p50=x.median(),
                    p95=x.quantile(0.95),
                    p99=x.quantile(0.99),
                )
            )
    pd.DataFrame(rows).to_csv(dest / "labels.csv", index=False)
    stats = dict(
        n=len(d),
        mismatch=int(d.y.ne(d.logged).sum()),
        nonclick_engaged=int((d.logged.eq(0) & d.engage.eq(1)).sum()),
        engage_observed=int(d.engage.count()),
        positive_dwell=int(d.dwell.count()),
        zero_dwell=int(d.page_time.eq(0).sum()),
        missing_dwell=int(d.page_time.isna().sum()),
        video_correlation=d.loc[d.note_type.eq(2), "dwell"].corr(d.video_duration),
    )
    (dest / "label_audit.md").write_text(
        f"""# {scene} 标签审计

按请求行号、笔记及出现次序匹配，并核对位置。点击主指标采用官方 qrels，辅助头使用曝光明细。互动按已记录曝光训练，缺失不补负例。停留只使用点击且正时长记录，零值的含义无法区分，归一化仅在训练集拟合。Qilin 论文第 3 节将观看时长描述为秒，原表 page_time 没有独立单位元数据。分折、类型、点击状态及字段统计见 labels.csv。

```
{json.dumps(stats,indent=2)}
```
"""
    )
    print("audit", scene, stats, flush=True)
    path = dest / "data.parquet"
    d.to_parquet(dest / "data.tmp", index=False)
    (dest / "data.tmp").replace(path)
    return d
