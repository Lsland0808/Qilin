from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import numpy as np
import pandas as pd
from PIL import Image
from rec_visual import match, select
from test_visual import Mock, test_shard
from extract_visual import shard
from report_visual import report


class RecTests(unittest.TestCase):
    def test_search(self):
        with TemporaryDirectory() as d:
            test_shard(Path(d))

    def test_boundary(self):
        df = pd.DataFrame(
            dict(qid=[1], start=[2], fold=["B"], candidate_id=["a"], pid=[4])
        )
        self.assertEqual(len(select(df, "B", dict(predict=[1], max_fit=1), 1)), 1)
        with self.assertRaises(ValueError):
            select(df, "B", dict(predict=[1], max_fit=2), 1)

    def test_cache(self):
        with TemporaryDirectory() as d:
            out = Path(d)
            path = str(out / "a.png")
            Image.new("RGB", (32, 32)).save(path)
            notes = pd.DataFrame(
                dict(
                    note_idx=[2, 1, 3, 4],
                    path=["cached", path, path, ""],
                    note_type=[1] * 4,
                )
            )
            prior = pd.DataFrame(
                dict(
                    note_idx=[1, 2, 3],
                    row=[0, 1, 2],
                    path=["old", "cached", path],
                    valid=[True, True, False],
                )
            )
            match(notes, prior)
            self.assertEqual(notes.search_row.tolist(), [1, -1, -1, -1])
            cache = np.eye(3, 3584, dtype=np.float16)
            x, s = shard(out / "part.npz", notes, Mock(), cache)
            self.assertTrue(np.array_equal(x[0], cache[1]))
            self.assertEqual(s.tolist(), ["ok", "ok", "ok", "empty"])
            self.assertTrue(np.array_equal(x, shard(out / "part.npz", notes, None)[0]))
            notes["valid"] = s == "ok"
            notes["status"] = s
            report(
                out, pd.DataFrame(dict(pid=[1, 2, 3, 4, 4], fold=["B"] * 5)), notes, 1.0
            )
            self.assertTrue((out / "reuse.csv").exists())
            cache[1] = np.nan
            with self.assertRaises(ValueError):
                shard(out / "bad.npz", notes, Mock(), cache)
