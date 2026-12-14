import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

from rolling_scores import target

CATS = ["note_type", "taxonomy1_id", "taxonomy2_id"]


def features(df, sources, folder):
    real = []
    for key in sources:
        df[key + "_rank"] = df.groupby("qid")[key].rank(pct=True, method="average")
        real.extend([key, key + "_rank"])
    df["base"] = df[[key + "_rank" for key in sources]].mean(axis=1)
    # 1 - Spearman correlation. Constant rankings have no measurable correlation.
    ranks = df[["cross_rank", "dcn_rank"]]
    centered = ranks - ranks.groupby(df.qid).transform("mean")
    scale = (centered**2).groupby(df.qid).transform("sum").prod(axis=1) ** 0.5
    rho = centered.prod(axis=1).groupby(df.qid).transform("sum") / scale
    df["disagreement"] = 1 - rho.fillna(0).clip(-1, 1)
    real += ["cover"]
    fit = df.fold.isin(["B", "C", "D", "smoke_train"])
    x = df[real].astype(float)
    mu = x[fit].mean()
    sd = x[fit].std().fillna(1).replace(0, 1)
    pieces = [((x - mu) / sd).fillna(0).values, df[real + CATS].isna().values]
    spec = dict(mean=mu.to_dict(), std=sd.to_dict())
    for key in CATS:
        vals = df[key].astype("string").fillna("<missing>")
        vocab = sorted(vals[fit].unique().tolist())
        spec[key] = vocab
        ids = pd.Categorical(vals, categories=vocab).codes.astype(int) + 1
        pieces.append(np.eye(len(vocab) + 1, dtype=np.float32)[ids])
    (folder / "preprocessing.json").write_text(json.dumps(spec))
    X = np.concatenate(pieces, axis=1, dtype=np.float32)
    if not np.isfinite(X).all():
        raise ValueError("features")
    np.save(folder / "X.npy", X)
    df.to_parquet(folder / "pages.parquet", index=False)


def build(out, data, folder, smoke=False):
    groups = []
    for fold in ["smoke"] if smoke else list("BCDE") + ["T1", "T2"]:
        if fold not in json.loads((out / "coverage.json").read_text())["folds"]:
            continue
        df, _, split = target(out, fold)
        for k in ["cross", "dcn"]:
            p = pd.read_parquet(out / fold / k / "scores.parquet")
            df[k] = p.set_index("candidate_id").score.loc[df.candidate_id].to_numpy()
        if smoke:
            df["fold"] = np.where(
                df.qid < 24, "smoke_train", np.where(df.qid < 36, "E", "T1")
            )
        df["qid"] = df.original_qid + np.where(df.fold.str.startswith("T"), 0, 100000)
        groups.append(df)
    df = (
        pd.concat(groups, ignore_index=True)
        .sort_values(["qid", "idx"])
        .reset_index(drop=True)
    )
    if df.candidate_id.duplicated().any():
        raise ValueError("duplicate candidate")
    wanted = set(df.pid)
    notes = []

    def cover(paths):
        if paths is None or len(paths) == 0:
            return 0
        try:
            with Image.open(data.parent / paths[0]) as im:
                im.verify()
            return 1
        except (OSError, ValueError, SyntaxError):
            return 0

    with ThreadPoolExecutor(8) as pool:
        for f in sorted((data / "notes").glob("*.parquet")):
            for batch in pq.ParquetFile(f).iter_batches(
                16384, columns=["note_idx", "image_path", *CATS]
            ):
                part = batch.to_pandas()
                part = part[part.note_idx.isin(wanted)].copy()
                part["cover"] = list(pool.map(cover, part.pop("image_path")))
                notes.append(part)
    df = df.join(pd.concat(notes).set_index("note_idx"), on="pid", validate="m:1")
    if df.cover.isna().any():
        raise ValueError("note join")
    features(df, ["cross", "dcn"], folder)
