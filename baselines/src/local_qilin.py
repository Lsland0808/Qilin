"""Local Parquet and DPR feature access for the Qilin baseline trainers."""

import os
from functools import lru_cache
from pathlib import Path

import numpy as np
from datasets import load_dataset


@lru_cache(maxsize=None)
def load_qilin(root, split):
    folder = Path(root).resolve() / split
    files = [str(file) for file in sorted(folder.glob("*.parquet"))]
    if not files:
        raise FileNotFoundError(f"No Qilin Parquet files in {folder}")
    data = load_dataset("parquet", data_files=files, split="train")
    if split.endswith(("_train", "_test")):
        data = data.add_column("_qilin_row", range(len(data)))
    return data


def qilin_image_path(root, relative_path):
    return Path(root).resolve().parent / relative_path


@lru_cache(maxsize=None)
def _mmap_vector_table(folder, split):
    return np.load(Path(folder) / f"{split}.npy", mmap_mode="r")


def text_vector(split, index, text):
    if "QILIN_DCN_FEATURES" in os.environ:
        return _mmap_vector_table(os.environ["QILIN_DCN_FEATURES"], split)[index].copy()
    # The two-update verification looks up vectors from its own trained DPR
    # checkpoint. Production always supplies the immutable float32 tables.
    return _smoke_vector(os.environ["QILIN_SMOKE_DPR"], split, int(index), text)


@lru_cache(maxsize=32768)
def _smoke_vector(checkpoint, split, index, text):
    return encode_text(checkpoint, [text])[0]


@lru_cache(maxsize=1)
def _encoder(checkpoint):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModel.from_pretrained(checkpoint, local_files_only=True).cuda().eval()
    return tokenizer, model


def encode_text(checkpoint, texts):
    import torch
    from utils import mean_token_pool

    tokenizer, model = _encoder(checkpoint)
    batch = tokenizer(
        texts, max_length=256, padding=True, truncation=True, return_tensors="pt"
    ).to("cuda")
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        states = model(**batch).last_hidden_state.float()
        vectors = mean_token_pool(states, batch["attention_mask"])
    return vectors.cpu().numpy()
