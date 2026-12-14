import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from evaluate import score
from models import lambdamart
from models.mlp import MLP, listnet
from models.self_attention import Attention


def run(folder, name, cfg):
    dest = folder / name
    dest.mkdir(exist_ok=True)
    kind, seed = name.split("_")
    torch.manual_seed(int(seed))
    rng = np.random.default_rng(int(seed))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    df = pd.read_parquet(folder / "pages.parquet")
    x = np.load(folder / "X.npy", mmap_mode="r")
    valid = df[df.fold == "E"]
    test = df[df.fold.str.startswith("T")]
    start = time.monotonic()
    if kind == "tree":
        model = lambdamart.train(x, df, cfg, dest)

        def predict(ids):
            return model.predict(x[ids], num_threads=1)
    else:
        model = (MLP if kind == "mlp" else Attention)(x.shape[1]).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
        base = df.base.to_numpy(dtype="float32")
        labels = df.y.to_numpy(dtype="float32")

        def batch(groups):
            lengths = np.array([len(g) for g in groups])
            ids = np.zeros((len(groups), lengths.max()), dtype=int)
            for i, g in enumerate(groups):
                ids[i, : len(g)] = g
            mask = torch.as_tensor(
                np.arange(ids.shape[1]) >= lengths[:, None], device=device
            )
            pred = model(
                torch.as_tensor(x[ids], device=device),
                mask,
                torch.as_tensor(base[ids], device=device),
            )
            return pred, mask, ids

        @torch.inference_mode()
        def predict(ids):
            return batch([ids])[0][0].cpu().numpy()

        groups = list(
            df[df.fold.isin(["B", "C", "D", "smoke_train"]) & (df.n > 0)]
            .groupby("qid")
            .groups.values()
        )
        val = list(valid.groupby("qid").groups.values())
        best = -1
        bs = cfg["batch"]
        for epoch in range(cfg["epochs"]):
            model.train()
            rng.shuffle(groups)
            for i in range(0, len(groups), bs):
                pred, mask, ids = batch(groups[i : i + bs])
                loss = listnet(pred, torch.as_tensor(labels[ids], device=device), mask)
                if not torch.isfinite(loss):
                    raise ValueError("nonfinite loss")
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1.0, error_if_nonfinite=True
                )
                opt.step()
            model.eval()
            with torch.inference_mode():
                preds = []
                for i in range(0, len(val), bs):
                    pred, mask, _ = batch(val[i : i + bs])
                    preds.extend(pred[~mask].cpu().numpy())
                metric = score(valid, preds)["NDCG@10"].mean()
            print(name, epoch, metric, flush=True)
            if metric > best:
                best = metric
                picked = epoch
                torch.save(model.state_dict(), dest / "model.pt")
            elif epoch - picked >= cfg["patience"]:
                break
        model.load_state_dict(
            torch.load(dest / "model.pt", map_location=device, weights_only=True)
        )
    elapsed = time.monotonic() - start
    pages = list(test.groupby("qid").groups.values())
    for ids in pages[:50]:
        predict(ids)
    latency = []
    predictions = []
    for i, ids in enumerate(pages):
        t = time.perf_counter_ns()
        pred = predict(ids)
        np.argsort(-pred, kind="stable")
        latency.append((time.perf_counter_ns() - t) / 1e6)
        if i < 100:
            order = rng.permutation(len(ids))
            np.testing.assert_allclose(
                predict(ids[order]), pred[order], atol=2e-5, rtol=1e-4
            )
        predictions.extend(pred)
    if not np.isfinite(predictions).all():
        raise ValueError("nonfinite predictions")
    test[["qid", "candidate_id", "pid", "idx"]].assign(score=predictions).to_parquet(
        dest / "predictions.parquet"
    )
    timing = dict(zip(["P50", "P95", "P99"], np.percentile(latency, [50, 95, 99])))
    timing.update(
        seconds=elapsed,
        peak_MiB=torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0,
    )
    (dest / "latency.json").write_text(json.dumps(timing))


if __name__ == "__main__":
    run(Path(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3]))
