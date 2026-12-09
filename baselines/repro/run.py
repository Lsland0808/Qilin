"""Run original trainers with bounded training and full exposure scoring."""

import argparse
import csv
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import torch
import yaml
from accelerate.utils import set_seed

from evaluator import calculate_metrics, load_csv
from local_qilin import encode_text, load_qilin
from trainer import trainer_class
from vlm_resume import train_vlm

TEST_ROWS = {"search": 6192, "recommendation": 11115}
SEED = 2026
BATCHES = {
    "cross": {"search": 32, "recommendation": 32},
    "dpr": {"search": 16, "recommendation": 16},
    "dcn": {"search": 128, "recommendation": 16},
    "vlm7b": {"search": 2, "recommendation": 2},
}
EPOCHS = {"cross": 3, "dpr": 2, "dcn": 10, "vlm7b": 2}
TEMPLATE = {"cross": "cross_encoder", "dpr": "dpr", "dcn": "dcn", "vlm7b": "vlm"}


def config_for(args):
    model, scene = args.model, args.scene
    template = "vlm7B" if model == "vlm7b" and scene == "recommendation" else TEMPLATE[model]
    config = yaml.safe_load((ROOT / f"config/{scene}_{template}_config.yaml").read_text())
    weight_name = "Qwen2-VL-7B-Instruct" if model == "vlm7b" else "bert-base-chinese"
    weight = str(args.models / weight_name)
    split, result_key = f"{scene}_test", "search_results" if scene == "search" else "rec_results"
    project = str(args.output)
    config.update(project_dir=project, base_project_dir=str(args.output / "prior_runs_unused"))
    m = config["model"]
    checkpoint_subdir = m["lora_checkpoint_dir"]
    m.update(
        model_name_or_path="" if model == "dcn" else weight,
        tokenizer_name_or_path=weight,
        base_lora_checkpoint_dir=checkpoint_subdir,
        lora_checkpoint_dir=str(args.output / "checkpoint"),
    )
    m.pop("bert_model_name_or_path", None)
    config["datasets"].update(
        dataset_name_or_path=str(args.data),
        tokenizer_name_or_path=weight,
        batch_size=2 if args.smoke else BATCHES[model][scene],
    )
    config["training"].update(num_epochs=1 if args.smoke else EPOCHS[model])
    if model == "dpr":
        config["training"]["negatives_x_device"] = False
    config["evaluation"].update(
        sample_num=2 if args.smoke or args.stop_after_updates else TEST_ROWS[scene],
        output_dir=str(args.output / "evaluation"),
        qrels_data_path=str(ROOT.parent / f"datasets/{scene}.test.qrels.csv"),
        test_data_key=split,
        results_key=result_key,
        machine_rank=0,
        num_machines=1,
    )
    if model == "vlm7b":
        if args.resumable_vlm:
            m["stable_fp32"] = True
            config["training"]["checkpoint_every_updates"] = args.checkpoint_every
        config["evaluation"]["vlm_score_batch_size"] = 2
    config["optimizer"]["kwargs"]["lr"] = float(config["optimizer"]["kwargs"]["lr"])
    config["optimizer"]["kwargs"]["eps"] = float(config["optimizer"]["kwargs"]["eps"])
    return config


def evaluate(trainer, args, config):
    trainer.evaluator.evaluate()
    evaluation = config["evaluation"]
    dataset = load_qilin(str(args.data), evaluation["test_data_key"])
    dataset = dataset.select(range(evaluation["sample_num"]))
    candidates = dataset[evaluation["results_key"]]
    expected = [
        Counter(int(item if isinstance(item, int) else item[0]) for item in row)
        for row in candidates
    ]
    predictions = defaultdict(list)
    with (Path(evaluation["output_dir"]) / "rerank_results.csv").open() as file:
        for row in csv.DictReader(file):
            score = float(row["score"])
            if not math.isfinite(score):
                raise ValueError(f"Non-finite score for qid={row['qid']} pid={row['pid']}")
            predictions[int(row["qid"])].append((int(row["pid"]), score))
    assert set(predictions) == set(range(len(expected))), "Incomplete request coverage"
    for qid, rows in predictions.items():
        assert Counter(pid for pid, _ in rows) == expected[qid], f"Candidate mismatch for qid={qid}"
    qrels = load_csv(evaluation["qrels_data_path"])
    ranking = {
        qid: [pid for pid, _ in sorted(rows, key=lambda row: row[1], reverse=True)]
        for qid, rows in predictions.items()
    }
    metrics = {
        "requests": len(expected),
        "candidates": sum(map(len, candidates)),
        "evaluated": calculate_metrics(ranking, qrels, [10, 100]),
        "first_1000": calculate_metrics({k: v for k, v in ranking.items() if k < 1000}, qrels, [10, 100]),
    }
    (args.output / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")


def train(args):
    if args.model == "dcn":
        if args.dpr_checkpoint and args.smoke:
            os.environ["QILIN_SMOKE_DPR"] = str(args.dpr_checkpoint)
        elif args.features:
            os.environ["QILIN_DCN_FEATURES"] = str(args.features)
        else:
            raise ValueError("DCN requires a smoke DPR checkpoint or production features")
    config = config_for(args)
    state_exists = args.resumable_vlm and (args.output / "resume.pt").is_file()
    args.output.mkdir(parents=True, exist_ok=state_exists)
    config_path = args.output / "config.yaml"
    effective_config = yaml.safe_dump(config, sort_keys=False)
    if state_exists:
        if config_path.read_text() != effective_config:
            raise ValueError("Refusing to resume with a different effective config")
        # Rebuild the base and initialize adapters before the complete state is restored.
        config["model"]["resume_from_training_state"] = True
    else:
        config_path.write_text(effective_config)
    set_seed(SEED)
    trainer = trainer_class[config["trainer"]](config)
    trainable = sum(param.numel() for group in trainer.optimizer.param_groups for param in group["params"])
    print(f"TRAINER_READY scene={args.scene} model={args.model} trainable={trainable}", flush=True)
    if args.resumable_vlm:
        if trainer.accelerator.mixed_precision != "no":
            raise ValueError("The V100 stability path requires ACCELERATE_MIXED_PRECISION=no")
        progress, paused = train_vlm(
            trainer, args.output, SEED, config["training"]["num_epochs"],
            config["datasets"]["batch_size"], args.checkpoint_every, args.stop_after_updates,
        )
        if paused:
            if args.probe_eval:
                evaluate(trainer, args, config)
                print("VLM_PROBE_EVAL_OK", flush=True)
            trainer.accelerator.end_training()
            print(f"VLM_CHECK_PAUSED updates={progress['updates']}", flush=True)
            return
        trainer.save_checkpoint(is_best=False)
        evaluate(trainer, args, config)
        trainer.accelerator.end_training()
        (args.output / "complete").touch()
        print(f"STAGE_OK model=vlm7b scene={args.scene} updates={progress['updates']}", flush=True)
        return

    step = updates = 0
    for epoch in range(1, config["training"]["num_epochs"] + 1):
        for batch in trainer.train_data_loader:
            loss = trainer._train_step(batch).detach().float().item()
            if not math.isfinite(loss):
                raise ValueError(f"Non-finite training loss at step {step + 1}")
            step += 1
            skipped = trainer.accelerator.optimizer_step_was_skipped
            updates += not skipped
            if step <= 2 or step % 50 == 0 or (args.smoke and skipped):
                print(f"TRAIN_UPDATE epoch={epoch} step={step} loss={loss:.6f} skipped={skipped}", flush=True)
                trainer.accelerator.log({"training/loss": loss}, step=step)
            if args.smoke and updates == 2:
                break
            if args.smoke and step == 12:
                raise RuntimeError("FP16 scaler did not complete two updates within twelve batches")
        if not args.smoke:
            trainer.save_checkpoint(suffix="latest_epoch", is_best=False)
    assert updates >= 2
    trainer.save_checkpoint(is_best=False)
    if not (args.model == "dpr" and not args.smoke):
        evaluate(trainer, args, config)
    trainer.accelerator.end_training()
    (args.output / "complete").touch()
    print(f"STAGE_OK model={args.model} scene={args.scene} updates={updates}", flush=True)


def encode(args):
    args.output.mkdir(parents=True, exist_ok=True)
    for split in ("notes", f"{args.scene}_train", f"{args.scene}_test"):
        data = load_qilin(str(args.data), split)
        columns = ["note_title", "note_content"] if split == "notes" else ["query"]
        data = data.select_columns(columns)
        destination = args.output / f"{split}.npy"
        if destination.is_file():
            existing = np.load(destination, mmap_mode="r")
            if existing.shape != (len(data), 768) or existing.dtype != np.float32:
                raise ValueError(f"Unexpected feature matrix {destination}")
            print(f"ENCODE_REUSE split={split} shape={existing.shape}", flush=True)
            continue
        temporary = destination.with_suffix(".partial.npy")
        array = np.lib.format.open_memmap(temporary, mode="w+", dtype=np.float32, shape=(len(data), 768))
        for start in range(0, len(data), 128):
            rows = data[start:start + 128]
            texts = rows["query"] if split != "notes" else [
                title + content for title, content in zip(rows["note_title"], rows["note_content"])
            ]
            vectors = encode_text(str(args.dpr_checkpoint), texts)
            if not np.isfinite(vectors).all():
                raise ValueError(f"Bad DPR vectors at {split}:{start}")
            array[start:start + len(vectors)] = vectors
            if start % 12800 == 0:
                print(f"ENCODE split={split} {start + len(vectors)}/{len(data)}", flush=True)
        array.flush()
        del array
        temporary.replace(destination)
    (args.output / "complete").touch()
    print(f"STAGE_OK encode scene={args.scene}", flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "encode"])
    parser.add_argument("scene", choices=TEST_ROWS)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", choices=BATCHES)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--features", type=Path)
    parser.add_argument("--dpr-checkpoint", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resumable-vlm", action="store_true")
    parser.add_argument("--checkpoint-every", type=int, default=500)
    parser.add_argument("--stop-after-updates", type=int)
    parser.add_argument("--probe-eval", action="store_true")
    args = parser.parse_args()
    if args.mode == "train" and (not args.model or not args.models):
        parser.error("train requires --model and --models")
    if args.mode == "encode" and not args.dpr_checkpoint:
        parser.error("encode requires --dpr-checkpoint")
    if args.resumable_vlm and (args.mode != "train" or args.model != "vlm7b" or args.smoke):
        parser.error("--resumable-vlm requires a VLM train run without --smoke")
    if args.checkpoint_every < 1 or (args.stop_after_updates is not None
                                    and (not args.resumable_vlm or args.stop_after_updates < 1)):
        parser.error("invalid checkpoint interval or --stop-after-updates")
    (train if args.mode == "train" else encode)(args)


if __name__ == "__main__":
    main()
