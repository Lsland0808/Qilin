import numpy as np
import pandas as pd
import json, math
from multitask import Dataset, encode, bank, fit, OUT, E1, FOLDS, save
from evaluate_multitask import load, summarize

CUT = 1732705000
END = 1732706088


def split(d, scene):
    train = d.fold.isin(["B"] if scene == "search" else FOLDS) & d.end.lt(CUT)
    val = d.fold.eq("B" if scene == "search" else "E") & d.start.ge(CUT) & d.end.lt(END)
    return train, val


def joint(frames, seeds):
    root = OUT / "joint"
    root.mkdir(exist_ok=True)
    scenes = ["search", "rec"]
    data = []
    banks = []
    subsets = []
    masks = []
    for scene, d in zip(scenes, frames):
        tr, va = split(d, scene)
        sub = d[tr | va | d.fold.str.startswith("T")].reset_index(drop=True)
        subsets.append(sub)
        masks.append(split(sub, scene))
        banks.append(bank(scene))
        plan = json.loads((E1[scene] / "coverage.json").read_text())["folds"]
        assert all(plan[f]["max_fit"] < g.start.min() for f, g in sub.groupby("fold"))
    arrays, spec = encode(subsets, [m[0] for m in masks])
    save(root / "preprocessing.json", spec)
    for i, s in enumerate(scenes):
        data.append(Dataset(s, subsets[i], arrays[i], *masks[i], banks[i]))
    assert [(len(d.train), len(d.val)) for d in data] == [(1441, 737), (40108, 1144)]
    steps = math.ceil(max(len(d.train) for d in data) / 32)
    predictions = [{}, {}]
    for seed in seeds:
        for kind in ["J0", "J1", "J2", "J3", "J4"]:
            folder = root / f"{kind}-{seed}"
            if kind == "J0":
                for d in data:
                    fit(folder / d.scene, [d], seed, kind, True, steps=steps)
            else:
                fit(folder, data, seed, kind, True, steps=steps)
            for i, d in enumerate(data):
                predictions[i][kind, seed] = load(
                    folder / d.scene if kind == "J0" else folder,
                    d.scene,
                    "test",
                    d.frame["test"],
                ).score.values
    del data, arrays
    # Single direction only. The vocabulary is for the Search target.
    masks = [d.fold.isin(FOLDS) for d in frames]
    arrays, spec = encode(frames, masks)
    save(root / "transfer_preprocessing.json", spec)
    search, rec = [
        Dataset(s, d, x, m, d.fold.eq("E"), b)
        for s, d, x, m, b in zip(scenes, frames, arrays, masks, banks)
    ]
    assert (
        frames[1].loc[frames[1].fold.isin(list("BCDE")), "end"].max()
        < frames[0].loc[frames[0].fold.eq("E"), "start"].min()
    )
    for seed in seeds:
        pre = root / f"pretrain-{seed}"
        fit(pre, [rec], seed, "J5", True)
        for name in ["J5-control", "J5"]:
            path = root / f"{name}-{seed}"
            fit(
                path,
                [search],
                seed,
                name,
                True,
                init=pre / "best.pt" if name == "J5" else None,
            )
            predictions[0][name, seed] = load(
                path, "search", "test", search.frame["test"]
            ).score.values
    for i, d in enumerate([search, rec]):
        summarize(d.frame["test"], predictions[i], root / d.scene, "J0", True)
