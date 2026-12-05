"""VOID DRAFT ENGINE v0 + speculative loop: exactness vs plain greedy on a deterministic toy model with the
verify / rollback interface (logic test; not a performance result)."""
import os, sys, unittest
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
from vz_draft_engine import NGramDrafter, speculative_generate  # noqa: E402


class ToyLM:
    """next token = f(last 2 tokens) via a fixed table; state = history (rollback truncates it)."""
    V = 11

    def __init__(self):
        self.h = []
        rng = np.random.default_rng(0)
        self.tab = rng.integers(0, self.V, (self.V, self.V))
        self.tab[3, 5], self.tab[5, 3] = 3, 5                        # a repeating cycle -> drafts get accepted

    def _logits(self, h):
        z = np.zeros(self.V)
        z[self.tab[h[-2] if len(h) > 1 else 0, h[-1]]] = 1.0
        return z

    def prefill(self, toks):
        self.h = list(toks)
        return self._logits(self.h)

    def verify(self, toks):
        self.base = len(self.h)
        out = []
        for t in toks:
            self.h.append(t)
            out.append(self._logits(self.h))
        return out

    def rollback(self, a):
        self.h = self.h[:self.base + a]


def greedy(prompt, steps):
    m = ToyLM()
    m.prefill(prompt)
    h, out = list(prompt), []
    for _ in range(steps):
        nxt = int(np.argmax(m._logits(h)))
        out.append(nxt)
        h.append(nxt)
    return out


class TestDraftEngine(unittest.TestCase):
    def test_ngram(self):
        d = NGramDrafter(3)
        self.assertEqual(d.propose([1, 2, 3, 9, 1, 2, 3], 2), [9, 1])
        self.assertEqual(d.propose([1, 2, 3], 2), [])
        self.assertEqual(d.propose([7, 8, 7], 3), [8, 7])

    def test_exact_vs_greedy(self):
        for prompt in ([3, 5], [1, 2, 3, 5, 3], [0, 9, 4]):
            for k in (0, 1, 3, 5):
                out, st = speculative_generate(ToyLM(), prompt, 20, NGramDrafter(4), k)
                self.assertEqual(out, greedy(prompt, 20))
                self.assertLessEqual(st["passes"], 19)
        out, st = speculative_generate(ToyLM(), [3, 5, 3, 5], 20, NGramDrafter(4), 4)
        self.assertGreater(st["tokens_per_pass"], 2.0)               # cycle: drafts accepted


if __name__ == "__main__":
    unittest.main()
