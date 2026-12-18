from pathlib import Path
import unittest, tempfile
from unittest.mock import patch
import pandas as pd
import g0_report as report


class TestReport(unittest.TestCase):
    def test_pairs(self):
        with tempfile.TemporaryDirectory() as base:
            root = Path(base)
            f = root / "tree_2026"
            f.mkdir()
            test = pd.DataFrame(
                dict(
                    qid=[0, 0, 1, 1],
                    pid=[1, 1, 2, 3],
                    idx=[0, 1, 0, 1],
                    candidate_id=list("abcd"),
                    cross=[2.0, 1.0, 1.0, 2.0],
                    note_type=[1, 1, 2, 1],
                    disagreement=[0.0, 0.0, 0.9, 0.9],
                    y=[1, 0, 0, 1],
                    n=1,
                )
            )
            test.assign(score=test.cross).to_parquet(f / "predictions.parquet")
            pages = [
                dict(qid=i, instances=list("abcd")[2 * i : 2 * i + 2], hist=[])
                for i in (0, 1)
            ]
            records = [
                dict(
                    qid=i,
                    order=[i, 1 - i],
                    display=[0, 1],
                    route="ok" if i == 0 else "timeout",
                    latency_ms=500,
                    tokens=[2],
                    compression=[32, 64],
                    ttft_ms=22,
                    decode_ms=400,
                    input_tokens=50,
                    peak_mib=1,
                )
                for i in (0, 1)
            ]
            with patch.dict(report.E1, search=root), patch.dict(report.E2, search=root):
                report.make_report(
                    "search",
                    root,
                    test,
                    pages,
                    dict(main=records, permute=records[:1]),
                    dict(upstream="cross"),
                )
            self.assertEqual(len(pd.read_parquet(root / "predictions.parquet")), 6)
            self.assertEqual(pd.read_csv(root / "validity.csv").fallback_rate[0], 0.5)
            self.assertEqual(
                pd.read_csv(root / "summary.csv")
                .query("model=='G0-4' and scope=='full'")["NDCG@10"]
                .iloc[0],
                1.0,
            )
