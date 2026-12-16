import json
from scene import SCENE, REC, REQUEST, RESULTS
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from evaluate import QRELS, audit

DETAIL = "rec_result_details_with_idx" if REC else "search_result_details_with_idx"


def read(data, split):
    rows = []
    for f in sorted((data / (SCENE + "_" + split)).glob("*.parquet")):
        cols = [REQUEST, "user_idx", DETAIL] + ([RESULTS] if split == "test" else [])
        for batch in pq.ParquetFile(f).iter_batches(512, columns=cols):
            for item in batch.to_pylist():
                yield item


def expand(data, split):
    rows = []
    for q, item in enumerate(read(data, split)):
        details = item[DETAIL]
        t = [d["request_timestamp" if REC else "search_timestamp"] for d in details]
        if not t or not np.isfinite(t).all():
            raise ValueError(("time", q))
        base = (q, item[REQUEST], item["user_idx"], min(t), max(t))
        by_id = defaultdict(deque)
        for d in sorted(details, key=lambda d: d["position"]):
            by_id[d["note_idx"]].append(d)
        candidates = item.get(RESULTS, [d["note_idx"] for d in details])
        for i, p in enumerate(candidates):
            pid = int(p[0] if isinstance(p, list) else p)
            d = by_id[pid].popleft() if by_id[pid] else {}
            rows.append(
                (*base, i, pid, d.get("position", np.nan), d.get("click", np.nan))
            )
    df = pd.DataFrame(
        rows,
        columns=["qid", REQUEST, "user", "start", "end", "idx", "pid", "position", "y"],
    )
    df["candidate_id"] = split + ":" + df.qid.astype(str) + ":" + df.idx.astype(str)
    if split == "test":
        truth = pd.read_csv(QRELS)
        keys = ["qid", "pid"]
        if (
            not pd.MultiIndex.from_frame(truth)
            .isin(pd.MultiIndex.from_frame(df[keys]))
            .all()
        ):
            raise ValueError("unmatched qrels")
        clicked = df.y.copy()
        df["y"] = (
            pd.MultiIndex.from_frame(df[keys])
            .isin(pd.MultiIndex.from_frame(truth))
            .astype(int)
        )
        df.attrs["mismatch"] = int((df.y != clicked).sum())
        df["n"] = df.qid.map(truth.groupby("qid").size())
    else:
        df["n"] = df.groupby("qid").y.transform("sum")
    if df.n.isna().any() or df.y.isna().any() or df.position.isna().any():
        raise ValueError("missing labels or positions")
    return df


def split_times(train, test, ratios):
    # Only closed training requests can affect validation/model selection.
    eligible = train[train.end < test.start.min()]
    cut = eligible.start.quantile(ratios, interpolation="higher").to_numpy()
    train["fold"] = np.array(list("ABCDE"))[
        np.searchsorted(cut, train.start, side="right")
    ]
    train.loc[train.end >= test.start.min(), "fold"] = "excluded"
    test["fold"] = (
        np.where(
            test.start < test.start.quantile(0.5, interpolation="higher"), "T1", "T2"
        )
        if REC
        else np.where(test.start <= train.end.max(), "T1", "T2")
    )
    return cut.tolist()


def prepare(out, data, root, cfg):
    train, test = [expand(data, k) for k in ("train", "test")]
    if (train.qid.nunique(), test.qid.nunique(), len(test)) != (
        (83437, 11115, 179401) if REC else (44024, 6192, 128191)
    ):
        raise ValueError("size")
    a = train.drop_duplicates("qid").copy()
    b = test.drop_duplicates("qid").copy()
    cuts = split_times(a, b, cfg["split"])
    # Requests crossing the validation start must not train the reranker.
    a.loc[(a.fold.isin(list("BCD"))) & (a.end >= cuts[-1]), "fold"] = "excluded"
    coverage = dict(
        cuts=cuts,
        history=(
            "masked recent clicks without event timestamps, official query retained"
            if REC
            else "original"
        ),
        eligible=int((a.end < b.start.min()).sum()),
        label_disagreements=test.attrs.get("mismatch", 0),
        official=audit(test, root, out),
        folds={},
        train_requests=len(a),
        test_requests=len(b),
        test_candidates=len(test),
        excluded=int((a.fold == "excluded").sum()),
        duplicates=int(test.duplicated(["qid", "pid"]).sum()),
    )
    train["fold"] = train.qid.map(a.set_index("qid").fold)
    test["fold"] = test.qid.map(b.set_index("qid").fold)
    for f in ["smoke", *(["smokeC"] if REC else []), "B", "C", "D", "E", "T1", "T2"]:
        part = b if f.startswith("T") else a
        target = part[part.fold == ({"smoke": "B", "smokeC": "C"}.get(f, f))]
        if f.startswith("smoke"):
            target = target.head(48)
        if target.empty:
            continue
        start = target.start.min().item()
        fit = a[(a.end < start) & (a.n > 0)]
        if f.startswith("smoke"):
            fit = fit.head(64)
        if fit.empty or fit.end.max() >= start:
            raise ValueError(f)
        coverage["folds"][f] = dict(
            fit=fit.qid.tolist(),
            predict=target.qid.tolist(),
            max_fit=fit.end.max().item(),
            min_target=start,
        )
        print(f, len(fit), len(target), start, flush=True)
    if REC and (len(coverage["folds"]) != 8 or coverage["eligible"] != 69520):
        raise ValueError("Rec coverage")
    train.to_parquet(out / "train.parquet")
    test.to_parquet(out / "test.parquet")
    (out / "coverage.json").write_text(json.dumps(coverage))
