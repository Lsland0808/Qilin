import unittest
import numpy as np
import torch, pandas as pd
from audit_multitask import targets
from multitask import Rank, losses
from joint_scene import split, CUT, END
from evaluate_multitask import calibrate, combine


class MT(unittest.TestCase):
    def test_labels(self):
        d = pd.DataFrame(
            dict(
                like=[0, 1, 0, 0],
                collect=[0, 0, np.nan, 0],
                comment=0,
                share=0,
                logged=[1, 0, 1, 1],
                page_time=[5, 7, 0, 4],
                video_duration=2,
                note_type=2,
                fold=["B", "C", "D", "E"],
            )
        )
        f = targets(d)
        self.assertTrue(np.isnan(f.engage[2]))
        self.assertEqual(f.engage[1], 1)
        self.assertEqual(f.normalized[3], 0)
        self.assertTrue(np.isnan(f.dwell[1]) and np.isnan(f.dwell[2]))

    def test_models(self):
        torch.set_num_threads(1)
        for k in ["MT", "J0", "J1", "J2", "J3", "J4", "J5"]:
            m = Rank(8, True, k).eval()
            t = torch.rand(2, 3, 5)
            t[0, :, 2:] = torch.nan
            x = torch.rand(2, 3, 8)
            v = torch.rand(2, 3, 3584)
            valid = torch.zeros(2, 3, dtype=torch.bool)
            z, a = m(x, v, valid, t[..., 0], 1)
            torch.testing.assert_close(z, m(x, v * 0, valid, t[..., 0], 1)[0])
            loss = losses(z, a, t, valid, (2, 3))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))

    def test_cutoff(self):
        d = pd.DataFrame(
            dict(
                fold=["B"] * 4,
                start=[CUT - 5, CUT - 3, CUT, END - 1],
                end=[CUT - 1, CUT, CUT + 1, END],
            )
        )
        tr, val = split(d, "search")
        self.assertEqual(tr.tolist(), [True, False, False, False])
        self.assertEqual(val.tolist(), [False, False, True, False])

    def test_calibration(self):
        w = calibrate(np.array([-2, -1, 0, 1, 2]), np.array([0, 1, 0, 1, 1]))
        p = pd.DataFrame(dict(score=[-1, 0, 1], p_engage=1, p_dwell=1))
        self.assertTrue((np.diff(combine(p, w, 0, 0)) > 0).all())
