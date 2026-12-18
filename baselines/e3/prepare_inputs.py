import hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from prompt import CFG

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e1"))
from evaluate import score, METRICS
from report import bootstrap

ROOT = Path("/root/lixuanlin/project1/runs")
DATA = Path("/root/lixuanlin/data/qilin/datasets")
E1 = {"search": ROOT / "e1-search/search-dual-1215", "rec": ROOT / "e1-rec/rec-dual-v1"}
E2 = {"search": ROOT / "e2-search/search-mm-v1", "rec": ROOT / "e2-rec/rec-mm-v1"}


def sample(pages, n):
    rng = np.random.default_rng(CFG["seed"])
    sizes = np.array([len(p["pid"]) for p in pages])
    groups = np.digitize(sizes, [11, 31])
    ids = []
    for k in np.unique(groups):
        subset = np.where(groups == k)[0]
        ids.extend(
            rng.choice(
                subset,
                size=min(len(subset), max(1, round(n * len(subset) / len(pages)))),
                replace=False,
            )
        )
    if len(ids) < n:
        ids.extend(
            rng.choice(
                np.setdiff1d(np.arange(len(pages)), ids), n - len(ids), replace=False
            )
        )
    return [pages[i] for i in sorted(ids[:n])]


def histories(train):
    c = train[train.y.eq(1)].sort_values(["end", "qid", "idx"])
    return {u: (g.end.to_numpy(), g.pid.to_numpy()) for u, g in c.groupby("user")}


def recent(users, user, start):
    if user not in users:
        return []
    ends, pids = users[user]
    n = ends.searchsorted(start, side="left")
    return pids[max(0, n - 10) : n][::-1].tolist()


def prepare(scene, training=False):
    rec = scene == "rec"
    raw = "recommendation" if rec else "search"
    key = "request_idx" if rec else "search_idx"
    root = E1[scene]
    df = pd.read_parquet(root / "pages.parquet").sort_values(["qid", "idx"])
    val = df[df.fold.eq("E")]
    test = df[df.fold.isin(["T1", "T2"])]
    assert (test.qid.nunique(), len(test)) == (
        (11115, 179401) if rec else (6192, 128191)
    )
    assert df.candidate_id.is_unique and val.end.max() < test.start.min()
    truth = pd.read_csv(
        Path(__file__).resolve().parents[2] / f"datasets/{raw}.test.qrels.csv"
    )
    assert np.array_equal(
        pd.MultiIndex.from_frame(test[["qid", "pid"]]).isin(
            pd.MultiIndex.from_frame(truth)
        ),
        test.y,
    )
    assert np.array_equal(test.qid, test.original_qid)
    upstream = {
        k: float(score(val, val[k])["NDCG@10"].mean()) for k in ("cross", "dcn")
    }
    best = max(upstream, key=upstream.get)
    users = histories(pd.read_parquet(root / "train.parquet"))
    sets = []
    wanted = set()
    splits = [("train", val), ("test", test)]
    if training:
        train = df[df.fold.isin(list("BCD")) & df.n.gt(0)]
        assert train.end.max() < val.start.min()
        splits.append(("train", train))
    for split, frame in splits:
        queries = pd.concat(
            [
                pd.read_parquet(f, columns=[key, "query"])
                for f in sorted((DATA / f"{raw}_{split}").glob("*.parquet"))
            ],
            ignore_index=True,
        )
        pages = []
        for qid, g in frame.groupby("qid"):
            r = g.iloc[0]
            q = queries.iloc[int(r.original_qid)]
            assert q[key] == r[key] and np.array_equal(g.idx, np.arange(len(g)))
            assert np.isfinite(g[best]).all() and len(g) <= 999
            up = np.argsort(-g[best].to_numpy(), kind="stable")
            hist = recent(users, r.user, r.start)
            pids = g.pid.tolist()
            wanted.update(pids)
            wanted.update(hist)
            pages.append(
                dict(
                    qid=int(qid),
                    scene="推荐" if rec else "搜索",
                    query="" if pd.isna(q["query"]) else q["query"],
                    pid=pids,
                    hist=hist,
                    up=up.tolist(),
                    rank=(np.argsort(up) + 1).tolist(),
                    instances=g.candidate_id.tolist(),
                )
            )
            if training and len(sets) == 2:
                pages[-1]["click"] = g.y.astype(int).tolist()
        sets.append(pages)
    notes = {}
    ids = np.array(list(wanted))
    for f in sorted((DATA / "notes").glob("*.parquet")):
        for block in pq.ParquetFile(f).iter_batches(
            32768, columns=["note_idx", "note_title", "note_content"]
        ):
            d = block.to_pandas()
            d = d[d.note_idx.isin(ids)].fillna("")
            for i, t, b in d.itertuples(index=False, name=None):
                if i in notes:
                    raise ValueError("duplicate note")
                notes[i] = (t, b)
    assert wanted == notes.keys()
    h = hashlib.sha256()
    for item in [*sets[0], *sets[1], *notes.items()]:
        h.update(json.dumps(item, ensure_ascii=False).encode())
    if training:
        return sets, notes, df, dict(upstream=best, validation=upstream)
    return (
        sets[0],
        sets[1],
        notes,
        test,
        dict(upstream=best, validation=upstream, input_hash=h.hexdigest()),
    )
