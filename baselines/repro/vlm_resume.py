"""Single-GPU VLM checkpoints and reproducible mid-epoch batches."""

import json
import os
import random
from pathlib import Path

import numpy as np
import torch

from vlm_diagnostics import NonFiniteVLM


def epoch_batches(trainer, seed, epoch, batch_size, cursor):
    loader = trainer.train_data_loader
    dataset = loader.dataset
    order = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(seed + epoch)).tolist()
    for start in range(cursor * batch_size, len(order), batch_size):
        rows = [dataset[i] for i in order[start:start + batch_size]]
        yield loader.collate_fn(rows)


def parameters(trainer):
    model = trainer.accelerator.unwrap_model(trainer.model)
    return {name: p for name, p in model.named_parameters() if p.requires_grad}


def save_state(path, trainer, progress):
    state = {
        "progress": progress,
        "model": {k: v.detach().cpu() for k, v in parameters(trainer).items()},
        "optimizer": trainer.optimizer.state_dict(),
        "scheduler": trainer.scheduler.state_dict(),
        "scaler": trainer.accelerator.scaler.state_dict() if trainer.accelerator.scaler else None,
        "random": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as file:
        torch.save(state, file)
        file.flush()
        os.fsync(file.fileno())
    if path.is_file():
        previous = path.with_name("resume.previous.pt")
        previous_temp = previous.with_suffix(".tmp")
        previous_temp.unlink(missing_ok=True)
        os.link(path, previous_temp)
        previous_temp.replace(previous)
    temporary.replace(path)
    print(f"RESUME_SAVED {path} {progress}", flush=True)


def load_state(path, trainer):
    # The queue only loads its own local checkpoint.
    state = torch.load(path, map_location="cpu", weights_only=False)
    params = parameters(trainer)
    if params.keys() != state["model"].keys():
        raise ValueError("Checkpoint trainable parameter names do not match the model")
    if (trainer.accelerator.scaler is None) != (state["scaler"] is None):
        raise ValueError("Checkpoint mixed precision setting does not match the model")
    with torch.no_grad():
        for name, param in params.items():
            param.copy_(state["model"][name])
    trainer.optimizer.load_state_dict(state["optimizer"])
    trainer.scheduler.load_state_dict(state["scheduler"])
    if trainer.accelerator.scaler:
        trainer.accelerator.scaler.load_state_dict(state["scaler"])
    random.setstate(state["random"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state["cuda"] is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    print(f"RESUME_LOADED {path} {state['progress']}", flush=True)
    return state["progress"]


def train_vlm(trainer, output, seed, epochs, batch_size, save_every, stop_after=None):
    if trainer.accelerator.num_processes != 1:
        raise ValueError("VLM resume currently supports one training process")
    path = Path(output) / "resume.pt"
    progress = load_state(path, trainer) if path.is_file() else dict(epoch=1, cursor=0, step=0, updates=0)
    if stop_after is not None and progress["updates"] >= stop_after:
        return progress, True
    for epoch in range(progress["epoch"], epochs + 1):
        start = progress["cursor"] if epoch == progress["epoch"] else 0
        for cursor, batch in enumerate(epoch_batches(trainer, seed, epoch, batch_size, start), start):
            step = progress["step"] + 1
            try:
                value = trainer._train_step(batch).detach().float().item()
            except (NonFiniteVLM, RuntimeError, ValueError) as error:
                inputs = batch["inputs"]
                scaler = trainer.accelerator.scaler
                info = {
                    "epoch": epoch, "batch": cursor, "step": step,
                    "updates": progress["updates"], "error": str(error),
                    "first_observed": getattr(error, "details", None),
                    "pairs": batch["pairs"],
                    "image_grid_thw": inputs["image_grid_thw"].tolist(),
                    "input_lengths": inputs["attention_mask"].sum(-1).tolist(),
                    "pixel_shape": list(inputs["pixel_values"].shape),
                    "pixel_dtype": str(inputs["pixel_values"].dtype),
                    "scaler": scaler.get_scale() if scaler else None,
                }
                with (Path(output) / "failures.jsonl").open("a") as file:
                    file.write(json.dumps(info, ensure_ascii=False) + "\n")
                raise
            skipped = trainer.accelerator.optimizer_step_was_skipped
            progress = dict(epoch=epoch, cursor=cursor + 1, step=step,
                            updates=progress["updates"] + (not skipped))
            updates = progress["updates"]
            if step <= 2 or step % 50 == 0 or skipped:
                print(f"TRAIN_UPDATE epoch={epoch} step={step} loss={value:.6f} skipped={skipped}", flush=True)
                trainer.accelerator.log({"training/loss": value}, step=step)
            if not skipped and updates % save_every == 0:
                save_state(path, trainer, progress)
            if stop_after is not None and updates >= stop_after:
                if skipped or updates % save_every:
                    save_state(path, trainer, progress)
                return progress, True
        progress.update(epoch=epoch + 1, cursor=0)
        save_state(path, trainer, progress)
    return progress, False
