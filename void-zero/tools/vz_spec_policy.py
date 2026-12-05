#!/usr/bin/env python3
"""VOID SPECULATIVE policy units (pure policy, no model code; VOID's own implementation).

Ideas (re-derived, sources in docs/research/EXTERNAL_PROJECTS_ANALYSIS.md):
  * ByteCostDraftGate  — extend a draft path only while expected gain beats the INCREMENTAL expert bytes it adds to
                         the verify pass (S2-MoE prune rule: path probability x time-per-token / incremental I/O time;
                         resident experts cost 0).  This is the "stop speculating when it costs more than it saves".
  * AdaptiveDraftLength — choose the draft length K by MEASURED tokens-per-second of whole draft+verify rounds, with a
                         test / set cycle and back-off when K = 0 wins (utility-driven speculation, Cascade-style).
  * VerifyByteModel     — bytes a verify pass of a set of draft tokens reads: dense once + union of experts not
                         resident (the quantity that matters on a storage-bound machine).
Acceptance alone is never used as the success signal; AdaptiveDraftLength scores measured time.
"""
import math


class VerifyByteModel:
    def __init__(self, dense_bytes, expert_bytes, resident=frozenset()):
        self.dense_bytes, self.expert_bytes, self.resident = int(dense_bytes), int(expert_bytes), set(resident)

    def new_bytes(self, seen, routes):
        """routes: iterable of (layer, expert); seen: set already counted (mutated copy returned)"""
        seen = set(seen)
        b = 0
        for key in routes:
            if key in seen:
                continue
            seen.add(key)
            if key not in self.resident:
                b += self.expert_bytes
        return b, seen

    def verify_bytes(self, token_routes):
        seen, b = set(), self.dense_bytes
        for r in token_routes:
            nb, seen = self.new_bytes(seen, r)
            b += nb
        return b


class ByteCostDraftGate:
    """decide, token by token, whether to append a proposed draft token to the path"""

    def __init__(self, model, bandwidth_Bps, time_per_token_s, score_threshold=1.0, max_depth=8, budget_s=0.0,
                 min_confidence=0.0, lam=1.0, eps=1e-9):
        if bandwidth_Bps <= 0 or time_per_token_s <= 0:
            raise ValueError("bandwidth and time per token must be > 0")
        self.m, self.bw, self.tpt = model, float(bandwidth_Bps), float(time_per_token_s)
        self.thr, self.max_depth, self.budget = float(score_threshold), int(max_depth), float(budget_s)
        self.min_conf, self.lam, self.eps = float(min_confidence), float(lam), float(eps)
        self.reset()

    def reset(self):
        self.prob, self.cost_s, self.seen, self.depth = 1.0, 0.0, set(), 0
        self.kept = self.rejected = 0

    def offer(self, confidence, routes):
        """confidence: draft probability of the proposed token; routes: (layer, expert) set the VERIFY of this token
        will need (routing capture of the draft).  Returns True if the token is kept."""
        depth = self.depth + 1
        p = self.prob * (max(confidence, 0.0) ** self.lam)
        nb, seen = self.m.new_bytes(self.seen, routes)
        inc = nb / self.bw
        score = p * self.tpt / (inc + self.eps)
        ok = (depth <= self.max_depth and confidence >= self.min_conf
              and (not self.budget or self.cost_s + inc <= self.budget)
              and (depth == 1 or score >= self.thr))
        if not ok:
            self.rejected += 1
            return False
        self.kept += 1
        self.prob, self.cost_s, self.seen, self.depth = p, self.cost_s + inc, seen, depth
        return True


class AdaptiveDraftLength:
    """test each candidate K for `test_iters` rounds, then run the best for `set_iters` rounds; repeat.
    Utility = accepted tokens per second of the whole round (draft + verify), measured by the caller."""

    def __init__(self, cap, test_iters=4, set_iters=16, max_backoff=8):
        cap = int(cap)
        if cap < 0:
            raise ValueError("cap must be >= 0")
        self.cands = sorted(set([0, min(1, cap), max(min(2, cap), cap // 2), cap]))
        self.test_iters, self.base_set, self.max_backoff = int(test_iters), int(set_iters), int(max_backoff)
        self.backoff = 1
        self._start_test()

    def _start_test(self):
        self.phase, self.ci, self.samples, self.util = "test", 0, [], {}

    def k(self):
        return self.cands[self.ci] if self.phase == "test" else self.best

    def record(self, tokens, seconds):
        u = tokens / max(seconds, 1e-12)
        if self.phase == "test":
            self.samples.append(u)
            if len(self.samples) >= self.test_iters:
                self.util[self.cands[self.ci]] = sum(self.samples) / len(self.samples)
                self.samples = []
                self.ci += 1
                if self.ci == len(self.cands):
                    self.best = max(self.cands, key=lambda c: (self.util[c], -c))
                    self.backoff = min(self.backoff * 2, self.max_backoff) if self.best == 0 else 1
                    self.phase, self.left = "set", self.base_set * self.backoff
            return
        self.left -= 1
        if self.left <= 0:
            self._start_test()


def expected_tokens(accept_p, k):
    """expected tokens per verify round for i.i.d. acceptance p and draft length k (incl. the bonus / correction)"""
    if k == 0:
        return 1.0
    if accept_p >= 1.0:
        return k + 1.0
    return (1 - accept_p ** (k + 1)) / (1 - accept_p)


if __name__ == "__main__":
    print(expected_tokens(0.8, 5), math.isfinite(expected_tokens(0.5, 3)))
