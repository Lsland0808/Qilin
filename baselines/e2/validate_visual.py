import numpy as np


def validate(x, status):
    mask = np.asarray(status) == "ok"
    if (
        x.shape != (len(mask), 3584)
        or x.dtype != np.float16
        or not np.isfinite(x).all()
    ):
        raise ValueError("invalid features")
    if np.any(x[~mask]) or not np.allclose(
        np.linalg.norm(x[mask].astype("f"), axis=1), 1, atol=0.001
    ):
        raise ValueError("mask/norm")
    return mask


def cosine(a, b):
    a, b = a.astype("f"), b.astype("f")
    sim = (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    if not np.all(sim >= 0.999):
        raise ValueError("cosine", sim.min())
    return float(sim.min())
