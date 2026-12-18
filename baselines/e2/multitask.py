import json, os, sys, math, time, shutil
from pathlib import Path
import pandas as pd
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from audit_multitask import OUT, ROOT, E1, FOLDS

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "e1"))
from models.mlp import listnet
from evaluate import score, METRICS
from report import bootstrap


def save(path, data):
    tmp = path.with_suffix(".tmp")
    if path.suffix == ".pt":
        torch.save(data, tmp)
    else:
        tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)


def space():
    if shutil.disk_usage(OUT).free < 100 * 2**30:
        raise RuntimeError("space below 100 GiB")


def stage(name, **kw):
    data = dict(stage=name, time=time.time(), **kw)
    print(data, flush=True)
    save(OUT / "status.json", data)


def encode(frames, masks):
    cats = ["note_type", "taxonomy1_id", "taxonomy2_id"]
    continuous = ["cross", "dcn", "cross_rank", "dcn_rank"]
    fit = pd.concat([d.loc[m, continuous + cats] for d, m in zip(frames, masks)])
    mu = fit[continuous].mean()
    sd = fit[continuous].std().replace(0, 1)
    vocab = {
        k: sorted(fit[k].astype("string").fillna("NA").unique().tolist()) for k in cats
    }

    def convert(d):
        x = d[continuous].astype(float)
        values = [
            ((x - mu) / sd).fillna(0).to_numpy(),
            d[continuous + cats].isna().to_numpy(),
        ]
        for k in cats:
            ids = (
                pd.Categorical(
                    d[k].astype("string").fillna("NA"), categories=vocab[k]
                ).codes.astype("int64")
                + 1
            )
            values.append(np.eye(len(vocab[k]) + 1, dtype="f")[ids])
        return np.concatenate(values, axis=1, dtype=np.float32)

    return [convert(d) for d in frames], dict(
        mean=mu.to_dict(), std=sd.to_dict(), vocab=vocab
    )


class Dataset:
    def __init__(self, scene, df, features, train, val, bank):
        self.scene = scene
        self.df = df
        self.sid = int(scene == "rec")
        first = df.drop_duplicates("qid")
        self.train = np.flatnonzero(
            train[first.index].to_numpy() & first.n.gt(0).to_numpy()
        )
        self.val = np.flatnonzero(val[first.index].to_numpy())
        self.test = np.flatnonzero(first.fold.str.startswith("T"))
        self.frame = {
            k: df[df.qid.isin(first.qid.iloc[getattr(self, k)])]
            for k in ["val", "test"]
        }
        self.lengths = df.groupby("qid").size().to_numpy()
        self.starts = np.cumsum(self.lengths) - self.lengths
        assert np.array_equal(self.starts, first.index)
        assert (
            first.iloc[self.train].end.max() < first.iloc[self.val].start.min()
            and first.iloc[self.val].end.max() < first.iloc[self.test].start.min()
        )
        self.visual, idx = bank
        rows = idx.row.loc[df.pid].to_numpy()
        self.rows = torch.tensor(rows, dtype=torch.long, device="cuda")
        self.valid = torch.tensor(idx.valid.loc[df.pid].to_numpy(), device="cuda")
        self.x = torch.tensor(features, device="cuda")
        self.target = torch.tensor(
            df[["base", "y", "engage", "normalized", "duration_norm"]].to_numpy(
                dtype="f"
            ),
            device="cuda",
        )
        assert torch.isfinite(self.x).all() and torch.isfinite(self.target[:, :2]).all()

    def batch(self, group, visual):
        lengths = self.lengths[group]
        offsets = np.arange(lengths.max())
        mask = offsets >= lengths[:, None]
        ix = self.starts[group, None] + offsets
        ix[mask] = 0
        ix = torch.as_tensor(ix, device="cuda")
        v = self.visual[self.rows[ix]] if visual else None
        return (
            self.x[ix],
            v,
            self.valid[ix],
            self.target[ix],
            torch.tensor(mask, device="cuda"),
        )


def bank(scene):
    folder = ROOT / f"e2-vision/{scene}-qwen2vl-v1"
    assert (folder / "vision.done").read_text().strip() == json.loads(
        (folder / "manifest.json").read_text()
    )["fingerprint"]
    idx = pd.read_parquet(folder / "note_index.parquet").set_index(
        "note_idx", verify_integrity=True
    )
    a = np.load(folder / "visual_features.npy", mmap_mode="r")
    assert a.shape == (len(idx), 3584) and np.array_equal(
        idx.sort_values("row").valid, np.load(folder / "visual_mask.npy")
    )
    return torch.tensor(np.asarray(a), device="cuda"), idx


class Rank(nn.Module):
    def __init__(self, width, visual, kind):
        super().__init__()
        self.visual = visual
        self.kind = kind
        self.scene = nn.Embedding(2, 8) if kind in ("J2", "J3", "J4") else None
        self.encoder = nn.Sequential(
            nn.Linear(width + (8 if self.scene else 0), 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.1),
        )
        self.head = nn.ModuleList(
            [nn.Linear(64, 1) for _ in range(2 if kind == "J4" else 1)]
        )
        if visual:
            self.project = nn.Sequential(
                nn.Linear(3584, 256), nn.ReLU(), nn.Linear(256, 64)
            )
            self.residual = nn.Linear(64, 1, bias=False)
            if kind in ("J3", "J4"):
                self.gates = nn.ModuleList([nn.Linear(128, 1) for _ in range(2)])
        self.aux = nn.Linear(64, 2)

    def forward(self, x, v, valid, base, sid):
        if self.scene is not None:
            x = torch.cat([x, self.scene.weight[sid].expand(*x.shape[:-1], -1)], dim=-1)
        h = self.encoder(x)
        z = base + self.head[sid if self.kind == "J4" else 0](h).squeeze(-1)
        if self.visual:
            r = self.project(v.float()) * valid[..., None]
            if self.kind in ("J3", "J4"):
                r = r * self.gates[sid](torch.cat([h, r], -1)).sigmoid()
            z = z + self.residual(r).squeeze(-1)
            h = h + r
        return z, self.aux(h)


def losses(z, a, t, mask, targets):
    loss = listnet(z.masked_fill(mask, -1e9), t[:, :, 1], mask)
    for i, k in enumerate(targets):
        if k is None:
            continue
        y = t[:, :, k]
        valid = ~mask & torch.isfinite(y)
        if valid.any():
            pred = a[..., i][valid]
            loss = loss + 0.1 * (
                F.binary_cross_entropy_with_logits(pred, y[valid])
                if i == 0
                else F.smooth_l1_loss(pred.sigmoid(), y[valid])
            )
    return loss


@torch.inference_mode()
def predict(model, data, split):
    model.eval()
    out = []
    ids = getattr(data, split)
    for i in range(0, len(ids), 64):
        x, v, valid, t, m = data.batch(ids[i : i + 64], model.visual)
        z, a = model(x, v, valid, t[..., 0], data.sid)
        out.append(torch.cat([z[..., None], a.sigmoid()], -1)[~m].cpu().numpy())
    p = np.concatenate(out)
    assert len(p) == len(data.frame[split]) and np.isfinite(p).all()
    return p


def fit(
    folder,
    datasets,
    seed,
    kind,
    visual,
    targets=(None, None),
    steps=None,
    init=None,
    smoke=False,
):
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / "complete").exists():
        return
    space()
    stage(str(folder.relative_to(OUT)), targets=targets)
    torch.manual_seed(seed)
    model = Rank(datasets[0].x.shape[1], visual, kind).cuda()
    if init:
        model.load_state_dict(torch.load(init, weights_only=True))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    bs = 32 if steps else 64
    count = 2 if smoke else steps or math.ceil(len(datasets[0].train) / bs)
    best = -np.inf
    picked = -1
    first = 0
    last = folder / "last.pt"
    if last.exists():
        ck = torch.load(last, weights_only=True)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        first, best, picked = ck["epoch"] + 1, ck["best"], ck["picked"]
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(first, 1 if smoke else 30):
        if epoch - picked > 5:
            break
        space()
        torch.manual_seed(seed + epoch)
        model.train()
        batches = []
        for d in datasets:
            rng = np.random.default_rng([seed, epoch, d.sid])
            batches.append(
                np.concatenate(
                    [
                        rng.permutation(d.train)
                        for _ in range(
                            math.ceil(count * bs / len(d.train)) if steps else 1
                        )
                    ]
                )[: count * bs]
            )
        for i in range(count):
            opt.zero_grad()
            total = 0
            for d, indices in zip(datasets, batches):
                x, v, valid, t, m = d.batch(indices[i * bs : (i + 1) * bs], visual)
                z, a = model(x, v, valid, t[..., 0], d.sid)
                total = total + losses(z, a, t, m, targets) / len(datasets)
            if not torch.isfinite(total):
                raise ValueError("loss")
            total.backward()
            norm = nn.utils.clip_grad_norm_(
                model.parameters(), 1.0, error_if_nonfinite=True
            )
            opt.step()
            if i == 0:
                print(
                    folder.name,
                    epoch,
                    "loss",
                    total.item(),
                    "grad",
                    norm.item(),
                    flush=True,
                )
        metrics = [
            score(d.frame["val"], predict(model, d, "val")[:, 0])["NDCG@10"].mean()
            for d in datasets
        ]
        value = float(np.mean(metrics))
        print(
            folder.name,
            epoch,
            "validation",
            metrics,
            "elapsed",
            time.monotonic() - start,
            flush=True,
        )
        if value > best:
            best, picked = value, epoch
            save(folder / "best.pt", model.state_dict())
        save(
            last,
            dict(
                model=model.state_dict(),
                optimizer=opt.state_dict(),
                epoch=epoch,
                best=best,
                picked=picked,
            ),
        )
    model.load_state_dict(torch.load(folder / "best.pt", weights_only=True))
    for d in datasets:
        for split in ["val", "test"]:
            pred = predict(model, d, split)
            f = d.frame[split][["qid", "candidate_id"]].copy()
            f[["score", "p_engage", "p_dwell"]] = pred
            f.to_parquet(folder / f"{d.scene}-{split}.parquet", index=False)
    save(
        folder / "metrics.json",
        dict(
            best=best,
            epoch=picked,
            steps=count,
            batch_per_scene=bs,
            training_sizes=[len(d.train) for d in datasets],
            repeated_per_epoch=[
                max(0, count * bs - len(d.train)) if steps else 0 for d in datasets
            ],
            seconds=time.monotonic() - start,
            peak_mib=torch.cuda.max_memory_allocated() / 2**20,
        ),
    )
    (folder / "complete").touch()
