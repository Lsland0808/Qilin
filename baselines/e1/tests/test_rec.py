import unittest
from unittest.mock import patch
import pandas as pd
import numpy as np
import prepare_candidates as pc
from report import cluster_ci


class Rec(unittest.TestCase):
    def test_cut(self):
        train = pd.DataFrame(dict(start=range(100), end=np.arange(100) + 2))
        test = pd.DataFrame(dict(start=[80, 81, 82, 82, 83]))
        with patch.object(pc, "REC", True):
            pc.split_times(train, test, [0.3, 0.5, 0.7, 0.9])
        self.assertEqual(test.fold.tolist(), ["T1", "T1", "T2", "T2", "T2"])
        self.assertLess(train[train.fold != "excluded"].end.max(), 80)

    def test_cluster(self):
        np.testing.assert_allclose(cluster_ci(np.ones((3, 5)), [0, 0, 1], 10), 1)
