#!/usr/bin/env python3
"""VOID ZERO — multi-request inference scheduler on one loaded model (final audit, software).

Several independent requests (prompt + number of new tokens) share ONE loaded model; each request owns a KV
session (vz_llm_kv_session_*), so the weights are loaded once and the KV caches never mix. The scheduler is
time-sliced and single-threaded: each scheduling step runs one unit of work of one request (a prefill chunk or
one decode token) and then moves to the next request (round robin). Admission control refuses a request whose
prompt + new tokens exceeds the model context, and queues requests beyond `max_active` KV sessions.

Two modes:
  * time-sliced (batched=False): one decode token of one request per step. Throughput = sequential; gives
    concurrency (interleaving, fair latency, bounded KV memory).
  * batched (batched=True, S1): a prompt still prefills on its own, but all requests in the decode phase advance
    together in ONE vz_llm_forward_batch call per step (every matrix multiply runs once over all of them, attention
    per request in its own KV session). Results stay bit-identical to running each request alone
    (tests/test_serve.py); the throughput gain is measured by `main` (results/s1/).
Not provided: multi-threaded or multi-device serving, a network front end.

    python3 tools/vz_serve.py --vzm /home/user/models/vzm/qwen2.5-0.5b-q4.vzm --requests 4 --new 16 --out r.json
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402


class Request:
    def __init__(self, rid, prompt, n_new):
        self.rid, self.prompt, self.n_new = rid, [int(t) for t in prompt], int(n_new)
        self.out, self.pos, self.sid, self.state = [], 0, None, "queued"
        self.t_submit = time.perf_counter()
        self.t_first = self.t_done = None
        self.error = None


class Scheduler:
    def __init__(self, model, max_active=8, prefill_chunk=64, batched=False):
        if max_active < 1 or max_active > 63:
            raise ValueError("max_active must be 1..63")
        self.m, self.max_active, self.chunk = model, max_active, max(1, prefill_chunk)
        self.queue, self.active, self.done = collections.deque(), [], []
        self.next_id, self.steps = 0, 0
        self.free_sids = []
        self.batched, self.batch_steps, self.batch_rows = batched, 0, 0

    def submit(self, prompt, n_new):
        r = Request(self.next_id, prompt, n_new)
        self.next_id += 1
        if not r.prompt or r.n_new < 1:
            r.state, r.error = "refused", "empty prompt or n_new < 1"
        elif len(r.prompt) + r.n_new > self.m.max_seq:
            r.state, r.error = "refused", f"prompt + new tokens {len(r.prompt) + r.n_new} > context {self.m.max_seq}"
        if r.state == "refused":
            self.done.append(r)
        else:
            self.queue.append(r)
        return r

    def _admit(self):
        while self.queue and len(self.active) < self.max_active:
            r = self.queue.popleft()
            r.sid = self.free_sids.pop() if self.free_sids else self.m.session_new()
            self.m.session_switch(r.sid)
            self.m.kv_release(0)                       # a reused session starts empty
            r.state = "prefill"
            self.active.append(r)

    def _finish(self, r):
        r.state, r.t_done = "done", time.perf_counter()
        self.active.remove(r)
        self.done.append(r)
        self.m.session_switch(0)
        self.free_sids.append(r.sid)

    def step(self):
        """one unit of work for the next active request; returns False when nothing is left"""
        self._admit()
        if not self.active:
            return False
        if self.batched:
            dec = [r for r in self.active if r.state == "decode"]
            pre = [r for r in self.active if r.state == "prefill"]
            if dec and (not pre or self.steps % 2 == 0):
                self.steps += 1
                return self._decode_batch(dec)
            r = pre[0] if pre else dec[0]
        else:
            r = self.active[self.steps % len(self.active)]
        self.steps += 1
        self.m.session_switch(r.sid)
        if r.state == "prefill":
            part = r.prompt[r.pos:r.pos + self.chunk]
            logits = self.m.forward(part, r.pos)
            r.pos += len(part)
            if r.pos < len(r.prompt):
                return True
            r.state = "decode"
        else:
            logits = self.m.forward([r.out[-1]], r.pos)
            r.pos += 1
        r.out.append(int(np.argmax(logits)))          # greedy
        if r.t_first is None:
            r.t_first = time.perf_counter()
        if len(r.out) >= r.n_new:
            self._finish(r)
        return True

    def _decode_batch(self, dec):
        logits = self.m.forward_batch([r.sid for r in dec], [r.out[-1] for r in dec])
        self.batch_steps += 1
        self.batch_rows += len(dec)
        for r, lg in zip(dec, logits):
            r.pos += 1
            r.out.append(int(np.argmax(lg)))
            if len(r.out) >= r.n_new:
                self._finish(r)
        return True

    def run(self):
        while self.step():
            pass
        self.release()
        return self.done

    def release(self):
        """free the idle KV sessions this scheduler created (active ones stay)"""
        self.m.session_switch(0)
        while self.free_sids:
            self.m.session_free(self.free_sids.pop())


def run_alone(model, prompt, n_new, chunk=64):
    """reference: one request on session 0, nothing else"""
    model.session_switch(0)
    model.kv_release(0)
    pos, out = 0, []
    while pos < len(prompt):
        logits = model.forward(prompt[pos:pos + chunk], pos)
        pos += len(prompt[pos:pos + chunk])
    out.append(int(np.argmax(logits)))
    while len(out) < n_new:
        logits = model.forward([out[-1]], pos)
        pos += 1
        out.append(int(np.argmax(logits)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vzm", required=True)
    ap.add_argument("--requests", type=int, default=4)
    ap.add_argument("--prompt-len", type=int, default=32)
    ap.add_argument("--new", type=int, default=16)
    ap.add_argument("--max-active", type=int, default=8)
    ap.add_argument("--max-seq", type=int, default=512)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    m = vz_lib.Model(a.vzm, max_seq=a.max_seq)
    rng = np.random.default_rng(0)
    prompts = [list(rng.integers(100, min(m.vocab, 20000), a.prompt_len)) for _ in range(a.requests)]
    t0 = time.perf_counter()
    ref = [run_alone(m, p, a.new) for p in prompts]
    t_seq = time.perf_counter() - t0
    s = Scheduler(m, max_active=a.max_active)
    for p in prompts:
        s.submit(p, a.new)
    t0 = time.perf_counter()
    done = sorted(s.run(), key=lambda r: r.rid)
    t_int = time.perf_counter() - t0
    b = Scheduler(m, max_active=a.max_active, batched=True)
    for p in prompts:
        b.submit(p, a.new)
    t0 = time.perf_counter()
    bdone = sorted(b.run(), key=lambda r: r.rid)
    t_bat = time.perf_counter() - t0
    gen = a.requests * a.new
    res = dict(model=os.path.basename(a.vzm), requests=a.requests, prompt_len=a.prompt_len, new=a.new,
               max_active=a.max_active,
               sequential_s=t_seq, interleaved_s=t_int, batched_s=t_bat,
               generated_tokens=gen, tok_per_s=dict(sequential=gen / t_seq, interleaved=gen / t_int,
                                                    batched=gen / t_bat),
               speedup_batched_vs_sequential=t_seq / t_bat,
               batch_steps=b.batch_steps, mean_batch=b.batch_rows / max(1, b.batch_steps),
               identical_to_alone=all(r.out == ref[r.rid] for r in done),
               batched_identical_to_alone=all(r.out == ref[r.rid] for r in bdone),
               ttft_s=[r.t_first - r.t_submit for r in done], total_s=[r.t_done - r.t_submit for r in done],
               batched_ttft_s=[r.t_first - r.t_submit for r in bdone],
               batched_total_s=[r.t_done - r.t_submit for r in bdone],
               note="wall-clock on this CPU host (software engine, not VOID hardware); prefill time is included "
                    "in every mode, so the decode-only gain is larger than the end-to-end speedup")
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("ttft_s", "total_s")}, indent=1))


if __name__ == "__main__":
    main()
