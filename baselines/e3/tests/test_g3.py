import unittest
import torch
from g3_core import batches, combine, serial


class G3(unittest.TestCase):
    def test_batches(self):
        for epoch in (0, 1):
            plan = list(batches(21270, 40108, epoch))
            self.assertEqual(len(plan), 3837)
            self.assertTrue(
                all(len(x) and len(y) and len(x) + len(y) <= 16 for x, y in plan)
            )
            for i, n in enumerate((21270, 40108)):
                order = [int(v) for pair in plan for v in pair[i]]
                self.assertEqual(sorted(order), list(range(n)))
                self.assertEqual(
                    order,
                    [int(v) for pair in batches(21270, 40108, epoch) for v in pair[i]],
                )

    def test_projections(self):
        for device in ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]:
            x = torch.diag(torch.arange(1.0, 17.0, device=device)).repeat(1, 2)
            for a in [x, x.T]:
                p = torch.zeros_like(a)
                p.grad = a.clone()
                combine([p], [a], False)
                torch.testing.assert_close(p.grad, 2 * a)
                p.grad = a.clone()
                combine([p], [a], True)
                expected = 2 * x.clone()
                expected[:4] = 0
                torch.testing.assert_close(
                    p.grad, expected if a.shape == x.shape else expected.T
                )
                p.grad = -a
                stats = combine([p], [a], True)
                self.assertEqual(stats["conflict_fraction"], 1)
                torch.testing.assert_close(p.grad, torch.zeros_like(a))
                p.grad = torch.zeros_like(p)
                combine([p], [torch.zeros_like(p)], True)
                self.assertTrue(torch.isfinite(p.grad).all())

    def test_serial(self):
        for failure in ("run", "verify", None):
            calls = []

            def run(k):
                calls.append(k)
                if failure == "run":
                    raise RuntimeError()

            def verify(k):
                if failure == "verify":
                    raise RuntimeError()

            if failure:
                with self.assertRaises(RuntimeError):
                    serial(run, verify)
                self.assertEqual(calls, ["shared"])
            else:
                serial(run, verify)
                self.assertEqual(calls, ["shared", "decoupled"])
