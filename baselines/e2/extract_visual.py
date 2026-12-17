import json, sys, shutil, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from prepare_visual_index import prepare, read_image, model, pixels, visual_weights
from validate_visual import validate, cosine
from report_visual import report


def atomic(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def space(out):
    if shutil.disk_usage(out).free < 100 * 2**30:
        raise RuntimeError("paused: free space below 100 GiB")


class Encoder:
    def __init__(self):
        import torch
        from safetensors import safe_open
        from transformers import Qwen2VLImageProcessor, Qwen2VLConfig
        from transformers.models.qwen2_vl.modeling_qwen2_vl import (
            Qwen2VisionTransformerPretrainedModel,
        )

        self.processor = Qwen2VLImageProcessor.from_pretrained(
            model, max_pixels=pixels, local_files_only=True
        )
        cfg = Qwen2VLConfig.from_pretrained(model, local_files_only=True).vision_config
        cfg._attn_implementation = "sdpa"
        net = Qwen2VisionTransformerPretrainedModel(cfg)
        weights = visual_weights()
        params = {}
        for f in set(weights.values()):
            with safe_open(str(model / f), framework="pt", device="cpu") as stream:
                for key, file in weights.items():
                    if file == f:
                        params[key[len("visual.") :]] = stream.get_tensor(key)
        net.load_state_dict(params, strict=True)
        self.net = net.eval().requires_grad_(False).cuda()
        self.batch = 16

    def forward(self, images):
        import torch

        with torch.inference_mode():
            batch = self.processor(
                images=images, return_tensors="pt", max_pixels=pixels
            )
            grid = batch.image_grid_thw
            counts = (grid.prod(1) // 4).tolist()
            if max(counts) > 256:
                raise ValueError("pixel budget")
            states = self.net(batch.pixel_values.cuda(), grid_thw=grid.cuda())
            x = torch.stack([part.float().mean(0) for part in states.split(counts)])
            return torch.nn.functional.normalize(x, dim=1).half().cpu().numpy()

    def encode(self, images):
        import torch

        result = np.zeros((len(images), 3584), np.float16)
        i = 0
        while i < len(images):
            group = images[i : i + self.batch]
            try:
                block = self.forward(group)
            except torch.cuda.OutOfMemoryError:
                if self.batch == 1:
                    raise
                self.batch //= 2
                print("OOM batch", self.batch)
                torch.cuda.empty_cache()
                continue
            for j in np.where(~np.isfinite(block).all(1) | (np.abs(block).max(1) == 0))[
                0
            ]:
                block[j] = self.forward([group[j]])[0]
            result[i : i + len(group)] = block
            i += len(group)
        return result


def shard(path, part, encoder, cache=None):
    ids = part.note_idx.to_numpy()
    if path.exists():
        with np.load(path) as z:
            if not np.array_equal(ids, z["ids"]):
                raise ValueError("shard identity")
            x, status = z["x"], z["status"]
            validate(x, status)
            return x, status
    x = np.zeros((len(ids), 3584), np.float16)
    status = np.full(len(ids), "ok", dtype="<U16")
    if cache is not None:
        rows = part.search_row.to_numpy()
        hit = rows >= 0
        x[hit] = cache[rows[hit]]
        validate(x[hit], status[hit])
        todo = np.flatnonzero(~hit)
    else:
        todo = np.arange(len(ids))
    with ThreadPoolExecutor(4) as pool:
        for start in range(0, len(todo), 16):
            batch = todo[start : start + 16]
            loaded = list(pool.map(read_image, part.path.iloc[batch]))
            status[batch] = [reason for _, reason in loaded]
            indices = [j for j, (im, _) in enumerate(loaded) if im is not None]
            if indices:
                block = encoder.encode([loaded[j][0] for j in indices])
                for j, v in zip(indices, block):
                    if np.isfinite(v).all() and np.any(v):
                        x[batch[j]] = v
                    else:
                        status[batch[j]] = "invalid_vector"
    status = np.asarray(status)
    validate(x, status)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, ids=ids, x=x, status=status)
    tmp.replace(path)
    return x, status


def main(out, rec=False):
    space(out)
    print("preflight", time.ctime())
    cache = None
    if rec:
        from rec_visual import prepare_rec

        pages, notes, meta, cache = prepare_rec()
    else:
        pages, notes, meta = prepare()
    manifest = out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != meta:
        raise ValueError("incompatible cache")
    atomic(manifest, meta)
    print(meta)
    encoder = Encoder()
    white = encoder.encode([Image.new("RGB", (448, 448), "white")])
    validate(white, ["ok"])
    np.save(out / "white_image.npy", white[0])
    smoke = notes.sample(512, random_state=2026)
    path = out / "smoke.npz"
    x, status = shard(path, smoke, encoder, cache)
    if not np.array_equal(shard(path, smoke, None)[0], x):
        raise ValueError("resume")
    if (status == "ok").sum() < 8 or "empty" not in status:
        raise ValueError("smoke coverage")
    for j in np.flatnonzero(status == "ok")[:8]:
        cosine(x[j : j + 1], encoder.encode([read_image(smoke.path.iloc[j])[0]]))
    if rec:
        hit = smoke.search_row.to_numpy() >= 0
        for group in [hit, ~hit]:
            idx = np.flatnonzero(group & (status == "ok"))
            if not len(idx):
                raise ValueError("reuse/new smoke coverage")
            j = idx[0]
            cosine(x[j : j + 1], encoder.encode([read_image(smoke.path.iloc[j])[0]]))
        if not np.array_equal(x[hit], cache[smoke.search_row.to_numpy()[hit]]):
            raise ValueError("cache mismatch")
        print("smoke reused", hit.sum())
    broken = out / "smoke-corrupt.bin"
    broken.write_bytes(b"invalid")
    if read_image(broken)[1] != "decode":
        raise ValueError("corrupt image")
    print("smoke passed", len(status), sum(status == "ok"))
    space(out)
    tmp = out / "visual_features.partial.npy"
    matrix = np.lib.format.open_memmap(
        tmp, mode="w+", dtype="float16", shape=(len(notes), 3584)
    )
    reasons = []
    streak = 0
    started = time.monotonic()
    for start in range(0, len(notes), 2048):
        space(out)
        part = notes.iloc[start : start + 2048]
        x, status = shard(out / f"part-{start:07}.npz", part, encoder, cache)
        if rec:
            rows = part.search_row.to_numpy()
            if not np.array_equal(x[rows >= 0], cache[rows[rows >= 0]]):
                raise ValueError("resumed cache mismatch")
            print(
                "shard",
                start,
                "new",
                sum((rows < 0) & (status == "ok")),
                "elapsed",
                round(time.monotonic() - started, 2),
            )
        for reason in status:
            if reason == "empty":
                continue
            streak = 0 if reason == "ok" else streak + 1
            if streak >= 32:
                raise ValueError("32 consecutive image failures")
        reasons.extend(status)
        matrix[start : start + len(x)] = x
        atomic(
            out / "status.json",
            dict(state="extracting", rows=len(reasons), batch=encoder.batch),
        )
        print(time.ctime(), len(reasons), len(notes), sum(status == "ok"))
    matrix.flush()
    notes["status"] = reasons
    notes["valid"] = notes.status == "ok"
    ids = notes[notes.valid].sample(100, random_state=2026).index
    replay = encoder.encode([read_image(notes.path[i])[0] for i in ids])
    minimum = cosine(matrix[ids], replay)
    del matrix
    tmp.replace(out / "visual_features.npy")
    np.save(out / "visual_mask.npy", notes.valid.to_numpy())
    report(out, pages, notes, minimum)
    atomic(
        out / "status.json",
        dict(state="completed", rows=len(notes), min_cosine=minimum),
    )
    (out / "vision.done").write_text(meta["fingerprint"])


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if not (out / "vision.done").exists():
        try:
            main(out, sys.argv[2:] == ["--rec"])
        except Exception as exc:
            atomic(out / "status.json", dict(state="failed", reason=str(exc)))
            raise
