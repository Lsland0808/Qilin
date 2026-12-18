import unittest, torch
from sft_dataset import example, Projector


class Fake:
    eos_token_id = 0

    def build(self, *a):
        return [1, 2, 3], None

    def encode(self, x, **kw):
        return list(map(ord, x))

    @property
    def tok(self):
        return self


class SFT(unittest.TestCase):
    def test_target(self):
        p = dict(qid=42, pid=[11, 22, 33, 44], up=[0, 3, 2, 1], click=[0, 1, 0, 1])
        for epoch in [0, 1]:
            ids, y, pids = example(p, {}, Fake(), epoch)
            self.assertEqual(
                [pids[int(k[1:]) - 1] for k in "".join(map(chr, y[:-1])).split(",")],
                [44, 22, 11, 33],
            )
            self.assertEqual(y[-1], 0)

    def test_mask(self):
        r = Projector(16, True)(
            torch.ones(2, 16), torch.ones(2, 3584), torch.tensor([False, True])
        )
        self.assertTrue((r[0] == 0).all())
