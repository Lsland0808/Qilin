"""One isolated subprocess per fold and upstream model."""

import json
from scene import SCENE, REC, REQUEST, RESULTS
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

from evaluate import align


def target(out, fold):
    plan = json.loads((out / "coverage.json").read_text())["folds"][fold]
    split = "test" if fold.startswith("T") else "train"
    df = pd.read_parquet(out / (split + ".parquet"))
    df = df[df.qid.isin(plan["predict"])].copy()
    if (
        df.qid.drop_duplicates().tolist() != plan["predict"]
        or df.start.min() <= plan["max_fit"]
    ):
        raise ValueError("fold mismatch")
    df["original_qid"] = df.qid
    df["qid"] = pd.factorize(df.qid)[0]
    return df, plan, split


def worker(out, fold, model):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "repro"))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    import dataset_factory as factory
    import run
    import torch
    from local_qilin import load_qilin

    data = Path(os.environ["QILIN_DATASETS"])
    directory = out / fold
    args = SimpleNamespace(
        output=directory / model,
        data=data,
        scene=SCENE,
        model=model,
        models=Path(os.environ["QILIN_MODELS"]),
        smoke=fold.startswith("smoke"),
        resumable_vlm=False,
        stop_after_updates=0,
        features=directory / "vectors",
        dpr_checkpoint=directory / "dpr/checkpoint",
    )
    df, plan, split = target(out, fold)
    if model == "vectors":
        run.encode(args)
        return
    train = load_qilin(str(data), SCENE + "_train").select(plan["fit"])
    test = load_qilin(str(data), SCENE + "_" + split).select(plan["predict"])
    if list(test[REQUEST]) != df.groupby("qid")[REQUEST].first().tolist():
        raise ValueError("row alignment")
    if RESULTS in test.column_names:
        test = test.remove_columns(RESULTS)
    test = test.add_column(RESULTS, df.groupby("qid").pid.agg(list).tolist())

    if REC and model == "dcn":

        def mask(d):
            return d.remove_columns("recent_clicked_note_idxs").add_column(
                "recent_clicked_note_idxs", [[] for _ in range(len(d))]
            )

        train, test = mask(train), mask(test)

    def load(root, key):
        if key == SCENE + "_train":
            return train
        if key == SCENE + "_test":
            return test
        return load_qilin(root, key)

    factory.load_qilin = load
    if model == "dcn":
        cls = factory.DCNTrainingDataProcessor
        dense = cls.get_note_dense_features

        def safe_note(self, idx):
            x = dense(self, idx)
            x[6:] = 0
            return x

        cls.get_note_dense_features = safe_note
        cls.get_user_dense_features = lambda self, idx: torch.zeros(42)

        def vector(self, item):
            return factory.text_vector(
                SCENE + "_" + split, item["_qilin_row"], item["query"]
            )

        factory.DCNTestDataProcessor.get_question_embedding = vector
    config_for = run.config_for

    def config(args):
        c = config_for(args)
        c["logger"]["log_with"] = None
        c["evaluation"]["sample_num"] = len(test)
        # No official test labels in rolling evaluation.
        qrels = directory / "labels.csv"
        df[df.y == 1][["qid", "pid"]].to_csv(qrels, index=False)
        c["evaluation"]["qrels_data_path"] = str(qrels)
        return c

    def evaluate(trainer, args, c):
        if model == "dpr":
            return
        trainer.evaluator.evaluate()
        df["score"] = align(df, args.output / "evaluation/rerank_results.csv")
        df[["candidate_id", "score"]].to_parquet(args.output / "scores.parquet")

    run.config_for = config
    run.evaluate = evaluate
    run.train(args)
    print("peak_MiB", torch.cuda.max_memory_allocated() / 2**20)


if __name__ == "__main__":
    worker(Path(sys.argv[1]), *sys.argv[2:])
