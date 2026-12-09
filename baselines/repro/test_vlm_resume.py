"""CPU checks for batch order, RNG, optimizer and scheduler across a restart."""
import random
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vlm_diagnostics import NonFiniteVLM, require_finite
from vlm_resume import train_vlm


class Trainer:
    def __init__(self):
        self.model = torch.nn.Sequential(torch.nn.Dropout(0.2), torch.nn.Linear(1, 1))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.01)
        self.scheduler = torch.optim.lr_scheduler.LinearLR(self.optimizer, total_iters=3)
        self.accelerator = SimpleNamespace(
            num_processes=1, scaler=None, optimizer_step_was_skipped=False,
            unwrap_model=lambda x: x, log=lambda *args, **kwargs: None,
        )
        self.train_data_loader = SimpleNamespace(dataset=list(range(11)), collate_fn=self.collate)
        self.batches = []

    def collate(self, rows):
        sample = [r + random.random() + np.random.random() for r in rows]
        self.batches.append((rows, sample))
        return torch.tensor(sample).unsqueeze(-1)

    def _train_step(self, batch):
        self.optimizer.zero_grad()
        loss = self.model(batch).square().mean()
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        return loss.detach()


class VLMResumeTest(unittest.TestCase):
    def test_mid_epoch_resume_matches_uninterrupted(self):
        def seeded():
            torch.manual_seed(2026)
            random.seed(2026)
            np.random.seed(2026)
            return Trainer()

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            uninterrupted = seeded()
            (root / "reference").mkdir()
            a, _ = train_vlm(uninterrupted, root / "reference", 2026, 2, 2, 2, 7)
            first = seeded()
            (root / "restart").mkdir()
            train_vlm(first, root / "restart", 2026, 2, 2, 2, 3)
            resumed = Trainer()
            b, _ = train_vlm(resumed, root / "restart", 2026, 2, 2, 2, 7)
            self.assertTrue((root / "restart" / "resume.previous.pt").is_file())
            self.assertEqual(a, b)
            self.assertEqual(uninterrupted.batches, first.batches + resumed.batches)
            self.assertEqual(uninterrupted.scheduler.state_dict(), resumed.scheduler.state_dict())
            for a, b in zip(uninterrupted.model.parameters(), resumed.model.parameters()):
                self.assertTrue(torch.equal(a, b))

    def test_reports_nan_and_inf(self):
        with self.assertRaises(NonFiniteVLM) as captured:
            require_finite("logits", torch.tensor([1.0, float("inf"), float("nan")]))
        details = captured.exception.details
        self.assertEqual(details["first_bad_offset"], 1)
        self.assertEqual(details["inf_count"], 1)
        self.assertEqual(details["nan_count"], 1)


if __name__ == "__main__":
    unittest.main()
