import unittest, tempfile
from pathlib import Path
from unittest.mock import patch
import queue_g0 as q


class Dummy:
    calls = 0

    def run(self, page, notes, mode, timeout):
        self.calls += 1
        return dict(
            qid=page["qid"],
            order=page["up"],
            display=[0, 1],
            route="timeout",
            latency_ms=12,
        )


class Resume(unittest.TestCase):
    def test_resume(self):
        engine = Dummy()
        with tempfile.TemporaryDirectory() as root, patch.object(q, "stage"):
            pages = [
                dict(qid=i, instances=["a", "b"], pid=[42, 42], up=[1, 0])
                for i in range(102)
            ]
            folder = Path(root) / "main"

            def run():
                return q.run_parts(engine, folder, "main", pages, {}, 10, "v1")

            self.assertEqual(len(run()), 102)
            run()
            self.assertEqual(engine.calls, 102)
            (folder / "part-000100.json").write_text("{")
            run()
            self.assertEqual(engine.calls, 104)
            pages[-1]["instances"][1] = "new"
            run()
            self.assertEqual(engine.calls, 106)
