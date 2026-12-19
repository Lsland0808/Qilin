"""Deterministic mixed batches and projections on the rank axis of each LoRA matrix."""

from collections import defaultdict
import numpy as np
import torch

SCENES = ("search", "rec")
KINDS = ("shared", "decoupled")


def batches(ns, nr, epoch):
    rng = np.random.default_rng(2026 + epoch)
    search, rec = rng.permutation(ns), rng.permutation(nr)
    a = b = 0
    for end in range(16, ns + nr + 16, 16):
        stop = min(end, ns + nr)
        x = round(stop * ns / (ns + nr))
        y = stop - x
        yield search[a:x], rec[b:y]
        a, b = x, y


def project(x, y):
    # [layer, rank, width]. Fit the shared basis to the joint gradient,
    # then fit each private basis to its own orthogonal residual.
    def top(z, k):
        basis = torch.linalg.eigh(z @ z.mT).eigenvectors[..., -k:]
        return basis @ (basis.mT @ z)

    z = x + y
    u = torch.linalg.eigh(z @ z.mT).eigenvectors[..., -8:]
    sx, sy = u @ (u.mT @ x), u @ (u.mT @ y)
    return sx + sy + top(x - sx, 4) + top(y - sy, 4)


@torch.no_grad()
def combine(params, first, decouple):
    groups = defaultdict(list)
    for p, x in zip(params, first, strict=True):
        groups[tuple(p.shape)].append((p, x))
    stats = []
    for shape, pairs in groups.items():
        assert min(shape) == 16
        x = torch.stack([v for _, v in pairs]).float()
        y = torch.stack([p.grad for p, _ in pairs]).float()
        if shape[0] != 16:
            x, y = x.mT, y.mT
        dot = (x * y).sum((1, 2))
        stats.append(
            torch.stack(
                [dot.sum(), x.square().sum(), y.square().sum(), (dot < 0).sum()]
            )
        )
        z = project(x, y) if decouple else x + y
        for (p, _), v in zip(pairs, z if shape[0] == 16 else z.mT):
            p.grad.copy_(v)
    dot, a, b, conflicts = torch.stack(stats).sum(0).tolist()
    return dict(
        cosine=dot / max(1e-30, a**0.5 * b**0.5),
        conflict_fraction=conflicts / len(params),
    )


def serial(run, verify):
    for kind in KINDS:
        run(kind)
        verify(kind)
