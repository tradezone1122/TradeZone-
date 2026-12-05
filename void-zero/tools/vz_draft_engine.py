#!/usr/bin/env python3
"""VOID DRAFT ENGINE v0 + speculative generation loop over the VOID MULTI-TOKEN ENGINE (verify / rollback).

Drafter v0 = prompt-lookup n-gram drafter: lives entirely in RAM (the token history only), reads ZERO weight bytes,
costs microseconds.  It proposes the tokens that followed the most recent earlier occurrence of the current suffix
(longest n first, n = nmax..1).  It is the zero-cost baseline that any model drafter must beat on NET time.

speculative_generate(model, prompt, steps, drafter, k) — greedy speculative decoding, exact w.r.t. the verify pass:
  committed token c; drafts d = drafter.propose(history, k); one pass over [c] + d (model.verify) gives the greedy token
  after every prefix; drafts are accepted while they equal it; the first mismatch (or the token after the last draft)
  is the next committed token; model.rollback(1 + accepted) keeps the state of the accepted prefix only.
The model interface: prefill(tokens) -> logits of the last position; verify(tokens) -> logits of every position;
rollback(a).  `KimiVerifyAdapter` provides it for tools/vz_kimi_real.KimiReal and its subclasses.
Statistics: passes, tokens, accepted drafts, tokens per pass, draft time, verify time — net speed = tokens / time.
"""
import time
import numpy as np


class NGramDrafter:
    def __init__(self, nmax=4, nmin=1):
        self.nmax, self.nmin = int(nmax), int(nmin)

    def propose(self, hist, k):
        if k <= 0:
            return []
        for n in range(min(self.nmax, len(hist) - 1), self.nmin - 1, -1):
            suf = hist[-n:]
            for i in range(len(hist) - n - 1, -1, -1):          # most recent earlier occurrence
                if hist[i:i + n] == suf:
                    out = hist[i + n:i + n + k]
                    if out:
                        return list(out)
        return []


class KimiVerifyAdapter:
    """prefill / verify / rollback over KimiReal (whole model: logits)."""

    def __init__(self, m):
        self.m = m

    def prefill(self, toks):
        return self.m.forward(list(toks))[-1]

    def verify(self, toks):
        return self.m.verify(list(toks))

    def rollback(self, a):
        self.m.rollback(a)


def speculative_generate(model, prompt, steps, drafter, k, adaptive=None):
    st = dict(passes=0, tokens=0, drafted=0, accepted=0, draft_s=0.0, verify_s=0.0)
    t = time.perf_counter()
    last = model.prefill(prompt)
    st["prefill_s"] = time.perf_counter() - t
    hist = list(prompt)
    c = int(np.argmax(last))
    out = [c]
    hist.append(c)
    while len(out) < steps:
        kk = adaptive.k() if adaptive is not None else k
        kk = min(kk, steps - len(out))
        t = time.perf_counter()
        d = drafter.propose(hist, kk) if kk > 0 else []
        t1 = time.perf_counter()
        lg = model.verify([c] + d)
        t2 = time.perf_counter()
        g = [int(np.argmax(r)) for r in lg]                        # greedy token after each prefix
        acc = 0
        while acc < len(d) and d[acc] == g[acc]:
            acc += 1
        new = d[:acc] + [g[acc]]                                    # accepted drafts + the correcting / bonus token
        model.rollback(1 + acc)                                     # keep c and the accepted drafts
        new = new[:steps - len(out)]
        out += new
        hist += new
        c = new[-1]
        st["passes"] += 1
        st["drafted"] += len(d)
        st["accepted"] += acc
        st["draft_s"] += t1 - t
        st["verify_s"] += t2 - t1
        if adaptive is not None:
            adaptive.record(len(new), (t2 - t))
    st["tokens"] = len(out)
    st["tokens_per_pass"] = round((len(out) - 1) / max(st["passes"], 1), 4)
    st["acceptance"] = round(st["accepted"] / max(st["drafted"], 1), 4)
    return out, st
