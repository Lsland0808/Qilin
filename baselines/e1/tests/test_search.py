import unittest
import numpy as np
import pandas as pd
from prepare_candidates import split_times
from evaluate import metrics, align
from io import StringIO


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
