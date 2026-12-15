import unittest
from io import StringIO

import numpy as np
import pandas as pd

from evaluate import align, metrics
from prepare_candidates import split_times


class TestSearch(unittest.TestCase):
    def test_time(self):
        train = pd.DataFrame(
            {"start": np.arange(100) // 2, "end": np.arange(100) // 2 + 1}
        )
        test = pd.DataFrame({"start": [42, 60]})
        split_times(train, test, [0.3, 0.5, 0.7, 0.9])
        self.assertEqual(train.groupby("start").fold.nunique().max(), 1)
        self.assertLess(train[train.fold != "excluded"].end.max(), 42)
        self.assertEqual(test.fold.tolist(), ["T1", "T2"])

    def test_metrics(self):
        self.assertEqual(metrics([0, 1, 1], 2)[1:3], [0.5, (0.5 + 2 / 3) / 2])
        self.assertEqual(metrics([0], 0), [0] * 5)

    def test_duplicates(self):
        df = pd.DataFrame(dict(qid=[0] * 3, pid=[1, 1, 2]))
        np.testing.assert_equal(
            align(df, StringIO("qid,pid,score\n0,1,3\n0,2,7\n0,1,5")), [3, 5, 7]
        )
        with self.assertRaises(ValueError):
            align(df, StringIO("qid,pid,score\n0,1,3\n0,2,7"))


class Pipeline(unittest.TestCase):
    def test_end_to_end(self):
        import json
        import tempfile
        from pathlib import Path

        import torch

        from build_features import features
        from report import report
        from train import run

        torch.set_num_threads(1)
        cfg = json.loads(Path("configs/search.json").read_text())
        cfg.update(epochs=2, trees=3, bootstrap=12, seed=[2026])
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rows = []
            for q in range(40):
                for i in range(2 + q % 7):
                    rows.append(
                        [
                            q,
                            i,
                            i,
                            str((q, i)),
                            i + 1,
                            int(i == q % 2),
                            1,
                            "B" if q < 20 else "E" if q < 30 else "T1",
                            i / 2,
                            (q + i) % 5,
                            i % 2,
                            i % 3,
                            i % 4,
                            i % 2,
                        ]
                    )
            df = pd.DataFrame(
                rows,
                columns=[
                    "qid",
                    "pid",
                    "idx",
                    "candidate_id",
                    "position",
                    "y",
                    "n",
                    "fold",
                    "cross",
                    "dcn",
                    "note_type",
                    "taxonomy1_id",
                    "taxonomy2_id",
                    "cover",
                ],
            )
            features(df, ["cross", "dcn"], folder)
            names = ["tree_2026", "mlp_2026", "attention_2026"]
            for name in names:
                run(folder, name, cfg)
            report(folder, names, cfg)
            self.assertTrue((folder / "E1_Search_Report.md").exists())


class TestParallel(unittest.TestCase):
    def test_parallel(self):
        from unittest.mock import patch
        import os, sys

        with (
            patch.dict(os.environ, QILIN_DATASETS=".", QILIN_RUN_ROOT="."),
            patch.object(sys, "argv", ["queue_search.py", "."]),
        ):
            import queue_search as q

            folds = ["smoke", "B", "C", "D", "E", "T1", "T2"]
            self.assertEqual(q.fold_groups(folds), [["B", "D", "T2"], ["C", "E", "T1"]])
            with patch.object(q.subprocess, "run") as call:
                q.run_group(1, ["C", "E", "T1"])
                self.assertEqual(
                    call.call_args.kwargs["env"]["CUDA_VISIBLE_DEVICES"], "1"
                )
