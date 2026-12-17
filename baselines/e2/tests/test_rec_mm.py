import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import pandas as pd
import torch

import multimodal as mm
from rec_queue import FOLDS, prerequisites, wait


class RecQueue(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.e = self.out / "e1"
        self.v = self.out / "vis"
        for root, marker, key in [
            (self.e, "report.done", "hash"),
            (self.v, "vision.done", "fingerprint"),
        ]:
            root.mkdir()
            (root / "manifest.json").write_text(json.dumps({key: "abc"}))
            (root / marker).write_text("abc")
            self.state(root, "completed")
        for folder, files in [
            (
                self.e,
                [
                    "pages.parquet",
                    "coverage.json",
                    "train.parquet",
                    "X.npy",
                    "tree_2026/predictions.parquet",
                ]
                + [
                    f + "/" + x
                    for f in FOLDS
                    for x in [
                        "cross/scores.parquet",
                        "dcn/scores.parquet",
                        "vectors/notes.npy",
                    ]
                ],
            ),
            (
                self.v,
                [
                    "note_index.parquet",
                    "visual_mask.npy",
                    "visual_features.npy",
                    "white_image.npy",
                ],
            ),
        ]:
            for name in files:
                path = folder / name
                path.parent.mkdir(exist_ok=True, parents=True)
                path.write_text("x")

    def state(self, root, state):
        (root / "status.json").write_text(json.dumps(dict(state=state)))

    def test_gate(self):
        self.state(self.e, "running")
        self.state(self.v, "extracting")
        probes = iter([True, False])
        seen = []

        def advance(n):
            self.assertEqual(n, 300)
            seen.append(json.loads((self.out / "status.json").read_text())["state"])
            self.state(self.e if len(seen) == 1 else self.v, "completed")

        wait(self.e, self.v, self.out, lambda: next(probes), advance)
        self.assertEqual(seen, ["waiting_inputs", "waiting_inputs", "waiting_gpu1"])

    def test_failure(self):
        self.state(self.v, "failed")
        with self.assertRaises(RuntimeError):
            prerequisites(self.e, self.v)
        self.state(self.v, "completed")
        (self.e / "B/vectors/notes.npy").unlink()
        with self.assertRaises(ValueError):
            prerequisites(self.e, self.v)
        (self.v / "vision.done").write_text("wrong")
        with self.assertRaisesRegex(ValueError, "marker"):
            prerequisites(self.e, self.v)

    def test_summary(self):
        test = pd.DataFrame(
            dict(
                qid=[0, 0, 1],
                pid=[1, 2, 1],
                candidate_id=["a", "b", "c"],
                idx=[0, 1, 0],
                y=[0, 1, 1],
                n=[1, 1, 1],
                cover=[False, True, True],
                note_type=[1, 2, 1],
                history_length=[4, 4, 0],
            )
        )
        test.assign(score=[0.0, 1.0, 1.0]).to_parquet(
            self.e / "tree_2026/predictions.parquet"
        )
        for k in range(1, 8):
            dest = self.out / f"E2-R{k}-2026"
            dest.mkdir()
            (dest / "metrics.json").write_text("{}")
            test.assign(**{str(rate): [0.0, 1.0, 1.0] for rate in mm.RATES}).to_parquet(
                dest / "predictions.parquet"
            )
        with patch.multiple(mm, E1=self.e, REC=True, PREFIX="E2-R", SCENE_NAME="Rec"):
            mm.summarize(test, self.out, range(1, 8), [2026], True)
        self.assertIn("打乱历史", (self.out / "E2_Rec_Report.md").read_text())
        self.assertIn("history_length", (self.out / "slices.csv").read_text())


class RecOrder(unittest.TestCase):
    def test_order(self):
        torch.manual_seed(1)
        torch.set_num_threads(1)
        hist = torch.randn(2, 10, 768)
        mask = torch.zeros(2, 10, dtype=torch.bool)
        mask[0] = True
        mask[1, 8:] = True
        alt, _ = mm.shuffled((hist, mask), [4, 5], 2026)
        torch.testing.assert_close(alt, mm.shuffled((hist, mask), [4, 5], 2026)[0])
        torch.testing.assert_close(hist[mask], alt[mask])
        torch.testing.assert_close(
            hist[~mask].sort(0).values, alt[~mask].sort(0).values
        )
        args = [
            torch.randn(2, 3, 8),
            mask[:, :3].clone().fill_(False),
            torch.randn(2, 3),
            torch.randn(2, 3, 3584),
            ~mask[:, :3],
            torch.randn(3584),
            hist,
            mask,
        ]
        model = mm.Fusion(8, 7, ordered=True)
        mm.verify(model, args)
        original = model(*args)
        other = model(*args[:-2], alt, mask)
        torch.testing.assert_close(original[0], other[0])
        self.assertFalse(torch.allclose(original[1], other[1]))
        mm.listnet(other, torch.randn(2, 3), args[1]).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
