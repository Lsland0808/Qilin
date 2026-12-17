"""Search and Rec E2. Candidate rows follow the immutable E1 pages table."""

import json, sys, time, os, subprocess, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e1"))
from models.mlp import MLP, listnet
from evaluate import score, QRELS, METRICS
from report import bootstrap
from scene import REC

ROOT = Path("/root/lixuanlin/project1/runs")
E1 = ROOT / "e1-search/search-dual-1215"
VIS = ROOT / "e2-vision/search-qwen2vl-v1"
if REC:
    from rec_queue import E1, VIS, FOLDS
PREFIX = "E2-R" if REC else "E2-"
SCENE_NAME = "Rec" if REC else "Search"
SEEDS = [2026, 2027, 2028]
RATES = [0, 0.1, 0.3, 0.5]
CFG = dict(
    lr=0.001, batch=64, epochs=30, patience=5, seeds=SEEDS, rates=RATES, history=10
)


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".json":
        tmp.write_text(json.dumps(obj, indent=2))
    else:
        torch.save(obj, tmp)
    tmp.replace(path)


class Fusion(MLP):
    def __init__(self, d, kind, ordered=REC):
        super().__init__(d)
        self.kind = kind
        if kind >= 2:
            self.visual = nn.Sequential(
                nn.Linear(3584, 256), nn.ReLU(), nn.Linear(256, 64)
            )
            self.residual = nn.Linear(64, 1, bias=False)
        if kind >= 4:
            self.gate = nn.Sequential(nn.Linear(128, 1), nn.Sigmoid())
        if kind >= 5:
            self.page = nn.MultiheadAttention(64, 4, batch_first=True)
        if kind >= 6:
            self.position = nn.Embedding(10, 64) if ordered else None
            self.project = nn.Linear(768, 64)
            self.user = nn.MultiheadAttention(64, 4, batch_first=True)

    def forward(self, x, mask, base, v, valid, white, hist, hmask):
        h = self.encoder(x)
        if self.kind >= 6:
            k = self.project(hist)
            if self.position is not None:
                k = k + self.position.weight[: k.shape[1]]
            empty = hmask.all(1)
            safe = hmask.clone()
            safe[empty, 0] = False
            ctx = self.user(h, k, k, key_padding_mask=safe, need_weights=False)[0]
            h = h + ctx.masked_fill(empty[:, None, None], 0.0)
        z = base + self.head(h).squeeze(-1)
        if self.kind >= 2:
            image = torch.where(valid[..., None], v, white if self.kind == 2 else 0.0)
            r = self.visual(image.float())
            if self.kind >= 4:
                r = r * self.gate(torch.cat([h, r], dim=-1))
            if self.kind >= 3:
                r = r * valid[..., None]
            z = z + self.residual(r).squeeze(-1)
            if self.kind >= 5:
                mix = h + r
                z = z + self.head(
                    self.page(mix, mix, mix, key_padding_mask=mask, need_weights=False)[
                        0
                    ]
                ).squeeze(-1)
        return z.masked_fill(mask, -1e9)


def past(train, pages):
    clicks = train[train.y == 1].sort_values(["end", "qid", "idx"])
    users = {u: (g.end.to_numpy(), g.pid.to_numpy()) for u, g in clicks.groupby("user")}
    ids = np.full((len(pages), 10), -1, dtype=np.int64)
    for i, (user, start) in enumerate(zip(pages.user, pages.start)):
        if user not in users:
            continue
        ends, pids = users[user]
        n = ends.searchsorted(start, side="left")
        if n:
            check(ends[n - 1] < start, "future history")
            row = pids[max(0, n - 10) : n]
            ids[i, : len(row)] = row
    return ids


def shuffled(history, qids, seed):
    vectors, mask = history
    order = np.tile(np.arange(mask.shape[1]), (len(mask), 1))
    for i, n in enumerate((~mask).sum(1).cpu().numpy()):
        if n > 1:
            order[i, :n] = np.random.default_rng([seed, int(qids[i])]).permutation(n)
    idx = torch.as_tensor(order, device=vectors.device)
    return vectors.gather(1, idx.unsqueeze(-1).expand_as(vectors)), mask


def histories(pages, smoke):
    raw = pd.read_parquet(E1 / "train.parquet")
    if REC:
        check(
            raw[["user", "start", "end", "pid", "y"]].notna().all().all()
            and raw.start.le(raw.end).all()
            and pages.start.notna().all(),
            "unverified history times",
        )
    ids = past(raw, pages)
    result = np.zeros((*ids.shape, 768), np.float32)
    for fold, g in pages.groupby("fold"):
        matrix = np.load(E1 / fold / "vectors/notes.npy", mmap_mode="r")
        i, j = np.where((ids >= 0) & (pages.fold.to_numpy() == fold)[:, None])
        if smoke:
            i, j = i[:100], j[:100]
        unique, inv = np.unique(ids[i, j], return_inverse=True)
        result[i, j] = matrix[unique][inv]
    check(np.isfinite(result).all(), "bad DPR")
    return result, ids < 0


class Data:
    def __init__(self):
        check(
            (VIS / "vision.done").exists() and (E1 / "report.done").exists(),
            "incomplete input",
        )
        df = pd.read_parquet(E1 / "pages.parquet")
        check(
            len(df) == (883175 if REC else 592701)
            and df.candidate_id.is_unique
            and df.qid.is_monotonic_increasing,
            "pages",
        )
        plan = json.loads((E1 / "coverage.json").read_text())["folds"]
        if REC:
            check(
                set(df.fold) == set(FOLDS)
                and np.isfinite(df[["cross", "dcn", "base"]]).all().all(),
                "Rec folds/scores",
            )
        for f, g in df.groupby("fold"):
            check(
                plan[f]["max_fit"] < g.start.min()
                and set(g.original_qid) == set(plan[f]["predict"]),
                f,
            )
        self.df = df
        pages = df.drop_duplicates("qid").reset_index(drop=True)
        self.pages = pages
        self.sizes = df.groupby("qid").size().to_numpy()
        self.starts = np.cumsum(self.sizes) - self.sizes
        self.train = np.flatnonzero(pages.fold.isin(list("BCD")) & (pages.n > 0))
        self.val = np.flatnonzero(pages.fold == "E")
        self.test = np.flatnonzero(pages.fold.isin(["T1", "T2"]))
        check(
            df[df.fold.isin(list("BCD"))].end.max() < pages.start[self.val].min()
            and pages.end[self.val].max() < pages.start[self.test].min(),
            "time",
        )
        self.testdf = df[df.fold.str.startswith("T")]
        check(
            (len(self.test), len(self.testdf))
            == ((11115, 179401) if REC else (6192, 128191)),
            "test coverage",
        )
        truth = pd.read_csv(QRELS)
        check(
            np.array_equal(
                pd.MultiIndex.from_frame(self.testdf[["qid", "pid"]]).isin(
                    pd.MultiIndex.from_frame(truth)
                ),
                self.testdf.y,
            ),
            "qrels",
        )
        index = pd.read_parquet(VIS / "note_index.parquet").set_index("note_idx")
        rows = index.row.loc[df.pid].to_numpy(dtype=np.int64)
        count = 450989 if REC else 492839
        check(
            index.index.is_unique
            and len(index) == count
            and np.array_equal(np.unique(rows), np.arange(count)),
            "mapping",
        )
        valid = np.load(VIS / "visual_mask.npy")
        if REC:
            check(
                valid.dtype == np.bool_
                and np.array_equal(valid, index.sort_values("row").valid),
                "visual mask",
            )
            self.testdf = self.testdf.copy()
            self.testdf["cover"] = valid[rows[df.fold.str.startswith("T").to_numpy()]]
        else:
            check(np.array_equal(valid[rows], df.cover), "mask")
        visual = np.load(VIS / "visual_features.npy", mmap_mode="r")
        check(visual.shape == (count, 3584) and visual.dtype == np.float16, "shape")
        self.v = torch.tensor(np.asarray(visual), device="cuda")
        for block in self.v.split(8192):
            check(torch.isfinite(block).all().item(), "visual nan")
        self.white = torch.tensor(
            np.load(VIS / "white_image.npy"), device="cuda", dtype=self.v.dtype
        )
        self.row = torch.tensor(rows, device="cuda")
        self.valid = torch.tensor(valid[rows], device="cuda")
        self.random = torch.tensor(
            np.random.default_rng(2026).random(len(valid))[rows], device="cuda"
        )
        x = np.load(E1 / "X.npy")
        # Remove the cover indicator and its null flag from the common trunk.
        x = np.delete(x, [4, 9], axis=1)
        check(len(x) == len(df) and np.isfinite(x).all(), "X")
        self.x = torch.tensor(x, device="cuda")
        self.base = torch.tensor(df.base.values, dtype=torch.float32, device="cuda")
        self.y = torch.tensor(df.y.values, dtype=torch.float32, device="cuda")
        self.history = None

    def batch(self, group, rate=0):
        length = self.sizes[group]
        pad = np.arange(length.max())[None, :] >= length[:, None]
        ids = self.starts[group, None] + np.arange(length.max())
        ids[pad] = 0
        ids = torch.as_tensor(ids, device="cuda")
        mask = torch.as_tensor(pad, device="cuda")
        valid = self.valid[ids] & (self.random[ids] >= rate) & ~mask
        hist, hm = (
            (None, None) if self.history is None else [v[group] for v in self.history]
        )
        return (
            self.x[ids],
            mask,
            self.base[ids],
            self.v[self.row[ids]],
            valid,
            self.white,
            hist,
            hm,
        ), self.y[ids]


def batches(ids):
    for i in range(0, len(ids), 64):
        yield ids[i : i + 64]


@torch.no_grad()
def predict(model, data, groups, rate=0):
    model.eval()
    result = []
    for group in batches(groups):
        args, _ = data.batch(group, rate)
        z = model(*args)
        result.append(z[~args[1]].cpu().numpy())
    values = np.concatenate(result)
    check(
        np.isfinite(values).all() and len(values) == data.sizes[groups].sum(),
        "prediction coverage",
    )
    return values


@torch.no_grad()
def verify(model, args):
    model.eval()
    scores = model(*args)
    order = torch.randperm(scores.shape[1], device=scores.device)
    other = [a[:, order] if i < 5 else a for i, a in enumerate(args)]
    torch.testing.assert_close(model(*other), scores[:, order], atol=3e-5, rtol=1e-4)
    if model.kind >= 6:
        empty = list(args)
        empty[-1] = torch.ones_like(args[-1])
        original = model(*empty)
        empty[-2] = torch.zeros_like(args[-2])
        torch.testing.assert_close(original, model(*empty))
    if model.kind >= 3:
        blank = list(args)
        blank[4] = torch.zeros_like(args[4])
        expected = model(*blank)
        blank[3] = torch.ones_like(args[3])
        torch.testing.assert_close(expected, model(*blank))
        if model.kind in (3, 4):
            torch.testing.assert_close(expected, MLP.forward(model, *args[:3]))


def fit(data, kind, seed, dest, smoke=False):
    dest.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(seed)
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    model = Fusion(data.x.shape[1], kind).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"])
    train = data.train[:128] if smoke else data.train
    val = data.val[:64] if smoke else data.val
    vdf = data.df[data.df.qid.isin(data.pages.qid.iloc[val])]
    verify(model, data.batch(train[:8])[0])
    first = 0
    best = -1
    picked = -1
    elapsed = 0
    if (dest / "last.pt").exists():
        ck = torch.load(dest / "last.pt", weights_only=True, map_location="cpu")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        first, best, picked, elapsed = (
            ck["next"],
            ck["best"],
            ck["picked"],
            ck["elapsed"],
        )
    for epoch in range(first, 1 if smoke else 30):
        if epoch - picked > 5:
            break
        model.train()
        torch.manual_seed(seed + epoch)
        for step, group in enumerate(
            batches(np.random.default_rng(seed + epoch).permutation(train))
        ):
            args, y = data.batch(group)
            loss = listnet(model(*args), y, args[1])
            check(torch.isfinite(loss).item(), "loss")
            opt.zero_grad()
            loss.backward()
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if step == 0:
                print(
                    dest.name,
                    "epoch",
                    epoch,
                    "update",
                    step + 1,
                    "loss",
                    loss.item(),
                    "grad",
                    norm.item(),
                    flush=True,
                )
        metric = score(vdf, predict(model, data, val))["NDCG@10"].mean().item()
        print(dest.name, "epoch", epoch, "val", metric, flush=True)
        if metric > best:
            best, picked = metric, epoch
            save(dest / "best.pt", model.state_dict())
        save(
            dest / "last.pt",
            dict(
                model=model.state_dict(),
                opt=opt.state_dict(),
                next=epoch + 1,
                best=best,
                picked=picked,
                elapsed=elapsed + time.monotonic() - start,
            ),
        )
    seconds = elapsed + time.monotonic() - start
    model.load_state_dict(torch.load(dest / "best.pt", weights_only=True))
    model.eval()
    groups = data.test[:32] if smoke else data.test
    frame = data.testdf.iloc[: data.sizes[groups].sum()][
        ["qid", "pid", "candidate_id", "idx"]
    ].copy()
    for rate in RATES:
        frame[str(rate)] = predict(model, data, groups, rate)
    frame.to_parquet(dest / "predictions.parquet", index=False)
    times = []
    with torch.inference_mode():
        for q in np.r_[groups[:30], groups]:
            torch.cuda.synchronize()
            t = time.perf_counter_ns()
            args, _ = data.batch(np.array([q]))
            model(*args).argsort(descending=True)
            torch.cuda.synchronize()
            times.append((time.perf_counter_ns() - t) / 1e6)
    save(
        dest / "metrics.json",
        dict(
            epoch=picked,
            val=best,
            seconds=seconds,
            peak_MiB=torch.cuda.max_memory_allocated() / 2**20,
            **dict(
                zip(
                    ["P50", "P95", "P99"],
                    np.percentile(times[30:], [50, 95, 99]).tolist(),
                )
            ),
        ),
    )


def summarize(test, out, kinds, seeds, smoke=False):
    base = pd.read_parquet(E1 / "tree_2026/predictions.parquet").set_index(
        "candidate_id"
    )
    check(
        base.index.is_unique and (smoke or len(base) == len(test)), "baseline coverage"
    )
    ref = score(test, base.score.loc[test.candidate_id].values)
    summary = [dict(model=PREFIX + "0", seed="E1", **ref.mean().to_dict())]
    tables = {0: ref}
    latency = []
    robust = []
    slices = []
    pairs = []
    g = test.groupby("qid")
    bucket = pd.DataFrame(
        dict(
            length=pd.cut(
                g.size(), [0, 10, 30, np.inf], labels=["1-10", "11-30", "31+"]
            ),
            missing=pd.cut(
                1 - g.cover.mean(),
                [-1, 0, 0.25, 0.5, 0.75, 0.999999, 1],
                labels=["0", "0-25%", "25-50%", "50-75%", "75-100%", "100%"],
            ),
            content=g.note_type.apply(lambda a: ",".join(map(str, sorted(set(a))))),
        )
    )
    if "history_length" in test:
        bucket["history_length"] = pd.cut(
            g.history_length.first(),
            [-1, 0, 3, 6, 10],
            labels=["0", "1-3", "4-6", "7-10"],
        )
    for kind in kinds:
        name = f"{PREFIX}{kind}"
        values = []
        for seed in seeds:
            dest = out / f"{name}-{seed}"
            frame = pd.read_parquet(dest / "predictions.parquet")
            check(
                frame.candidate_id.tolist() == test.candidate_id.tolist(),
                "candidate mismatch",
            )
            latency.append(
                dict(
                    model=name,
                    seed=seed,
                    **json.loads((dest / "metrics.json").read_text()),
                )
            )
            for rate in RATES:
                table = score(test, frame[str(rate)].to_numpy())
                row = dict(model=name, seed=seed, **table.mean().to_dict())
                robust.append(dict(rate=rate, **row))
                if rate == 0:
                    values.append(table)
                    summary.append(row)
        tables[kind] = sum(values) / len(values)
        summary.append(dict(model=name, seed="mean", **tables[kind].mean().to_dict()))
        if REC:
            std = pd.DataFrame([v.mean() for v in values]).std(ddof=0)
            summary.append(dict(model=name, seed="std", **std.to_dict()))
        for right in sorted({0, 1, kind - 1} - {kind}):
            delta = (tables[kind] - tables[right]).to_numpy()
            low, high = bootstrap(delta, 20 if smoke else 10000)
            for metric, d, l, h in zip(METRICS, delta.mean(0), low, high):
                pairs.append(
                    dict(
                        model=name,
                        reference=f"{PREFIX}{right}",
                        metric=metric,
                        delta=d,
                        low=l,
                        high=h,
                    )
                )
    for kind, table in tables.items():
        for col in bucket:
            for label, part in table.groupby(bucket[col], observed=True):
                slices.append(
                    dict(
                        model=f"{PREFIX}{kind}",
                        field=col,
                        bucket=label,
                        count=len(part),
                        **part.mean().to_dict(),
                    )
                )
    for filename, rows in [
        ("summary", summary),
        ("latency", latency),
        ("mask_robustness", robust),
        ("slices", slices),
        ("paired_bootstrap", pairs),
    ]:
        pd.DataFrame(rows).to_csv(out / (filename + ".csv"), index=False)
    lines = [
        f"# {SCENE_NAME} E2 多模态重排",
        f"共 {len(ref)} 个请求，{len(test)} 个候选。多种子先逐请求平均，再配对重采样。",
        (
            "E2-R0 为 E1 LambdaMART。R1–R7 依次为无视觉、白图、显式屏蔽、门控、页内注意力、有序历史与同窗口乱序历史。"
            if REC
            else "E2-0 为 E1 LambdaMART。E2-1 至 6 依次为无视觉、白图、显式屏蔽、门控、页内注意力和历史交叉注意力。"
        ),
        f"延迟单位为毫秒，包含缓存特征读取、单请求推理和排序。{PREFIX}0 仅复用预测。",
        "|模型|NDCG@10|MRR@10|MAP@10|",
        "|---|---:|---:|---:|",
    ]
    for k, m in tables.items():
        lines.append(
            f"|{PREFIX}{k}|" + "|".join(f"{v:.6f}" for v in m.mean().values[:3]) + "|"
        )
    for p in pairs:
        if p["metric"] == "NDCG@10":
            lines.append(
                f"\n{p['model']} 相对 {p['reference']} 变化 {p['delta']:+.5f}，95% 区间 [{p['low']:.5f}, {p['high']:.5f}]。"
            )
    if 6 not in kinds:
        lines.append("历史组暂停，原因见 history.json。")
    if REC:
        lines.append("\n## H2 分项判断（NDCG@10，逐项 95% 区间）")
        for left, right, label in [
            (3, 1, "视觉"),
            (3, 2, "缺图屏蔽"),
            (4, 3, "门控"),
            (5, 4, "候选交互"),
            (6, 5, "历史"),
            (7, 6, "打乱历史"),
        ]:
            for pair in pairs:
                if (pair["model"], pair["reference"], pair["metric"]) == (
                    PREFIX + str(left),
                    PREFIX + str(right),
                    "NDCG@10",
                ):
                    result = (
                        "提升"
                        if pair["low"] > 0
                        else "下降" if pair["high"] < 0 else "证据不足"
                    )
                    lines.append(f"- {label}（R{left} 相对 R{right}）{result}。")
    (out / f"E2_{SCENE_NAME}_Report.md").write_text("\n".join(lines) + "\n")


def main(out):
    def stage(name):
        print(time.ctime(), name, flush=True)
        save(
            out / "status.json",
            dict(
                stage=name,
                time=time.time(),
                state="completed" if name == "completed" else "running",
            ),
        )

    stage("preflight")
    check(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "1"
        and torch.cuda.device_count() == 1,
        "GPU binding",
    )
    manifest = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        config=CFG,
        vision=json.loads((VIS / "manifest.json").read_text()),
        e1=json.loads((E1 / "manifest.json").read_text())["hash"],
    )
    file = out / "manifest.json"
    if file.exists():
        check(json.loads(file.read_text()) == manifest, "changed inputs")
    save(file, manifest)
    data = Data()
    kinds = list(range(1, 8 if REC else 7))
    stage("history")
    try:
        hist, mask = histories(data.pages, False)
        if REC:
            data.testdf["history_length"] = np.repeat(
                (~mask[data.test]).sum(1), data.sizes[data.test]
            )
        history = tuple(torch.as_tensor(x, device="cuda") for x in (hist, mask))
        save(
            out / "history.json",
            dict(
                available=int((~mask.all(1)).sum()),
                requests=len(mask),
                source=(
                    "recommendation_train.end < request.start"
                    if REC
                    else "search_train.end < request.start"
                ),
                test_available=int((~mask[data.test].all(1)).sum()),
            ),
        )
    except (FileNotFoundError, ValueError, KeyError) as exc:
        kinds = list(range(1, 6))
        save(out / "history.json", dict(paused=str(exc)))
    for smoke in (True, False):
        folder = out / "smoke" if smoke else out
        if REC and not smoke:
            stage("E2-R0")
            baseline = pd.read_parquet(E1 / "tree_2026/predictions.parquet").set_index(
                "candidate_id", verify_integrity=True
            )
            check(len(baseline) == len(data.testdf), "baseline coverage")
            save(
                out / "baseline.json",
                score(data.testdf, baseline.score.loc[data.testdf.candidate_id].values)
                .mean()
                .to_dict(),
            )
        seeds = SEEDS[:1] if smoke else SEEDS
        for seed in seeds:
            for k in kinds:
                dest = folder / f"{PREFIX}{k}-{seed}"
                if all(
                    (dest / p).exists()
                    for p in ["metrics.json", "predictions.parquet", "best.pt"]
                    + (["complete"] if REC else [])
                ):
                    continue
                stage(str(dest.relative_to(out)))
                data.history = history if k >= 6 else None
                if k == 7:
                    data.history = shuffled(history, data.pages.qid.to_numpy(), seed)
                fit(data, k, seed, dest, smoke)
                if REC:
                    (dest / "complete").touch()
        stage("smoke-report" if smoke else "report")
        test = (
            data.testdf.iloc[: data.sizes[data.test[:32]].sum()]
            if smoke
            else data.testdf
        )
        summarize(test, folder, kinds, seeds, smoke)
        (folder / "complete").touch()
    stage("completed")


if __name__ == "__main__":
    out = Path(sys.argv[1])
    try:
        main(out)
    except BaseException:
        save(out / "status.json", dict(state="failed", trace=traceback.format_exc()))
        raise
