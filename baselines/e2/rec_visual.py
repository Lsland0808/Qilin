"""Rec E2 visual inputs from the frozen E1 prediction windows."""

import hashlib
import json

import numpy as np
import pandas as pd

from prepare_visual_index import base, lookup, prepare

runs = base / "project1/runs"
rec = runs / "e1-rec/rec-dual-v1"
search = runs / "e2-vision/search-qwen2vl-v1"
counts = dict(B=209733, C=208704, D=188515, E=96822, T1=89226, T2=90175)


def select(frame, fold, plan, count):
    group = frame[frame.qid.isin(plan["predict"])]
    if (
        len(group) != count
        or not group.fold.eq(fold).all()
        or group.qid.drop_duplicates().tolist() != plan["predict"]
        or not group.start.gt(plan["max_fit"]).all()
    ):
        raise ValueError(f"invalid Rec window {fold}")
    return group[["candidate_id", "pid", "fold"]]


def match(notes, index):
    prior = index.set_index("note_idx", verify_integrity=True).reindex(notes.note_idx)
    prior.index = notes.index
    same = prior.path.eq(notes.path)
    hit = same & prior.valid.eq(True) & notes.path.ne("")
    notes["search_row"] = prior.row.where(hit, -1).astype("int64")
    notes["reuse"] = np.select(
        [hit, prior.row.isna(), ~same], ["hit", "new", "path_changed"], "retry"
    )


def prepare_rec():
    plan = json.loads((rec / "coverage.json").read_text())["folds"]
    groups = []
    for split, folds in [("train", "BCDE"), ("test", ("T1", "T2"))]:
        frame = pd.read_parquet(
            rec / f"{split}.parquet",
            columns=["qid", "start", "pid", "candidate_id", "fold"],
        )
        groups.extend(select(frame, f, plan[f], counts[f]) for f in folds)
    pages = pd.concat(groups, ignore_index=True)
    if pages.candidate_id.duplicated().any() or pages.isna().any().any():
        raise ValueError("invalid Rec candidates")

    # Recompute the original joint model, preprocessing and Search index hash.
    _, original, meta = prepare()
    previous = json.loads((search / "manifest.json").read_text())
    if (
        previous["commit"][:7] != "66f75be"
        or (search / "vision.done").read_text().strip() != meta["fingerprint"]
        or any(previous[k] != v for k, v in meta.items() if k != "commit")
    ):
        raise ValueError("incompatible Search encoder or data")
    index = pd.read_parquet(search / "note_index.parquet")
    pd.testing.assert_frame_equal(original, index[original.columns])
    cache = np.load(search / "visual_features.npy", mmap_mode="r")
    mask = np.load(search / "visual_mask.npy")
    if (
        cache.shape != (len(index), 3584)
        or cache.dtype != np.float16
        or not np.array_equal(mask, index.valid)
        or not np.array_equal(mask, index.status.eq("ok"))
    ):
        raise ValueError("invalid Search cache")

    notes = lookup(pages, True)
    match(notes, index)
    h = hashlib.sha256(meta["fingerprint"].encode())
    for frame in [pages, notes]:
        h.update(pd.util.hash_pandas_object(frame).values.tobytes())
    h.update((rec / "coverage.json").read_bytes())
    meta.update(
        source=str(rec),
        search_fingerprint=meta["fingerprint"],
        fingerprint=h.hexdigest(),
        exposures=len(pages),
        notes=len(notes),
        reused=int(notes.search_row.ge(0).sum()),
        pending=int((notes.search_row.lt(0) & notes.path.ne("")).sum()),
    )
    return pages, notes, meta, cache
