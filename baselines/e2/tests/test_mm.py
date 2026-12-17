import unittest
import torch
import pandas as pd
from multimodal import Fusion, verify, past, listnet


class TestMM(unittest.TestCase):
    def test_history(self):
        t = pd.DataFrame(
            dict(
                user=[1, 1, 1, 2],
                y=[1, 1, 1, 1],
                end=[2, 3, 4, 1],
                qid=range(4),
                idx=0,
                pid=[11, 12, 13, 14],
            )
        )
        ids = past(t, pd.DataFrame(dict(user=[1, 3], start=[3, 10])))
        self.assertEqual(ids[0, :2].tolist(), [11, -1])
        self.assertTrue((ids[1] == -1).all())

    def test_variants(self):
        torch.set_num_threads(1)
        mask = torch.tensor([[False, True, True], [False, False, False]])
        args = [
            torch.randn(2, 3, 8),
            mask,
            torch.randn(2, 3),
            torch.randn(2, 3, 3584),
            ~mask,
            torch.randn(3584),
            torch.randn(2, 3, 768),
            mask.clone(),
        ]
        args[-1][0] = True
        for k in range(1, 7):
            model = Fusion(8, k)
            verify(model, args)
            model.train()
            loss = listnet(model(*args), torch.randn(2, 3), mask)
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(
                all(torch.isfinite(p.grad).all() for p in model.parameters())
            )

    def test_new_smoke_path(self):
        import tempfile
        from pathlib import Path
        from unittest.mock import patch
        from multimodal import fit
        with tempfile.TemporaryDirectory() as root:
            dest=Path(root)/'smoke'/'E2-1-2026'
            with patch('torch.cuda.reset_peak_memory_stats',side_effect=RuntimeError('device check')):
                with self.assertRaisesRegex(RuntimeError,'device check'):
                    fit(None,1,2026,dest,True)
            self.assertTrue(dest.is_dir())
