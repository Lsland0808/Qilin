from pathlib import Path
import hashlib
import json
import subprocess
import pandas as pd
import pyarrow.parquet as pq
from PIL import Image

base = Path("/root/lixuanlin")
data = base / "data/qilin"
model = base / "models/qilin-official/Qwen2-VL-7B-Instruct"
source = base / "project1/runs/e1-search/search-dual-1215/pages.parquet"
pixels = 448**2


def read_image(path):
    if not path:
        return None, "empty"
    try:
        with Image.open(data / path) as im:
            return im.convert("RGB"), "ok"
    except FileNotFoundError:
        return None, "missing"
    except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
        return None, "decode"


def visual_weights():
    keys = json.loads((model / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    return {k: v for k, v in keys.items() if k.startswith("visual.")}


def prepare():
    pages = pd.read_parquet(
        source, columns=["pid", "fold", "note_type", "cover", "candidate_id"]
    )
    if (
        set(pages.fold) != set(["B", "C", "D", "E", "T1", "T2"])
        or pages.candidate_id.duplicated().any()
    ):
        raise ValueError("Search pages")
    notes = lookup(pages, False)
    h = hashlib.sha256()
    for f in [
        source,
        model / "config.json",
        model / "preprocessor_config.json",
        model / "model.safetensors.index.json",
        *[model / x for x in sorted(set(visual_weights().values()))],
    ]:
        with f.open("rb") as stream:
            for block in iter(lambda: stream.read(8 << 20), b""):
                h.update(block)
    h.update(notes.to_csv(index=False).encode())
    manifest = dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        model=str(model),
        source=str(source),
        max_pixels=pixels,
        dim=3584,
        pooling="mean L2 float32 to float16",
        fingerprint=h.hexdigest(),
        notes=len(notes),
        exposures=len(pages),
    )
    return pages, notes, manifest


def lookup(pages, rec):
    wanted = set(pages.pid)
    parts = []
    files = sorted((data / "datasets/notes").glob("*.parquet"))
    for file in files:
        for batch in pq.ParquetFile(file).iter_batches(
            32768, columns=["note_idx", "image_path"] + (["note_type"] if rec else [])
        ):
            df = batch.to_pandas()
            parts.append(df[df.note_idx.isin(wanted)].copy())
    notes = pd.concat(parts).sort_values("note_idx").reset_index(drop=True)
    if set(notes.note_idx) != wanted or len(notes) != len(wanted):
        raise ValueError("notes join")
    notes["path"] = notes.pop("image_path").map(
        lambda x: x[0] if x is not None and len(x) else ""
    )
    notes["row"] = notes.index
    return notes
