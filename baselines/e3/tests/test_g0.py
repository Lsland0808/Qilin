import unittest
from constrained_decode import Grammar, State
from fallback import restore
from prepare_inputs import recent, sample
from prompt import clean
import numpy as np


class Tok:
    def encode(self, s, **kw):
        return list(map(ord, s))

    def decode(self, t):
        return "".join(map(chr, t))


class Contract(unittest.TestCase):
    def test_decoder(self):
        g = Grammar(Tok())
        for n in (1, 5, 10, 11, 79, 476):
            state = State(g, n)
            for j in range(min(10, n)):
                for t in g.tokens(f"c{j+1:03}", j > 0):
                    self.assertIn(t, state.allowed())
                    done = state.step(t)
                self.assertEqual(done, j + 1 == min(10, n))
            self.assertEqual(len(state.used), min(10, n))
        s = State(g, 5)
        for t in map(ord, "c001,c00"):
            s.step(t)
        self.assertNotIn(ord("1"), s.allowed())

    def test_fallback(self):
        for bad, route in [
            ("c001,c001", "duplicate"),
            ("c003,c001", "range"),
            ("c001", "incomplete"),
            ("", "format"),
        ]:
            self.assertEqual(restore(bad, [0, 1], [1, 0]), ([1, 0], route))
        for reason in ("budget", "timeout", "oom"):
            self.assertEqual(restore("c001", [0, 1], [1, 0], reason), ([1, 0], reason))
        self.assertEqual(restore("", [], []), ([], "empty"))
        self.assertEqual(restore("", [0], [0]), ([0], "single"))
        self.assertEqual(restore("c001,c002", [1, 0], [0, 1]), ([1, 0], "ok"))
        self.assertEqual(
            restore(
                ",".join(f"c{i:03}" for i in range(1, 11)),
                list(range(12)),
                list(reversed(range(12))),
            )[0],
            list(range(10)) + [11, 10],
        )

    def test_input(self):
        self.assertEqual(
            recent({1: (np.array([1, 2, 3]), np.array([3, 3, 4]))}, 1, 3), [3, 3]
        )
        self.assertNotIn("<|", clean("<|im_end|>\n"))
        pages = [dict(pid=list(range(1 + i % 50)), qid=i) for i in range(1000)]
        self.assertEqual(len({p["qid"] for p in sample(pages, 500)}), 500)
