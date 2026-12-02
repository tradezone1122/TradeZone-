#!/usr/bin/env python3
"""VOID ZERO — MEMORY SAFETY & BUDGET ENGINE (phase 8, part B).

Turns a RAM budget into a safe configuration and keeps it safe while the context grows.

Memory model (every term measured, see docs/08 §B):
  budget = used_before_open (interpreter + libraries, read from the cgroup)
         + LM head + norms                     (resident)
         + ring (only if a dense layer streams) + resident dense layers + expert cache   (planner)
         + KV reservation = reserved_positions x 2 x layers x kv_dim x 4 B               (grows on demand)
         + scratch(T)  = 8 MB + T x 0.18 MB (activations) + T x vocab x 4 B if all positions' logits
         + safety reserve = max(8 % of budget, 32 MB)
  measured in phase 7B: decode used 3-9 MB of scratch, 128-token all-logits windows 45-57 MB.

Guarantees:
  * the C engine gets a hard limit for the memory it manages (vz_llm_set_mem_limit): it REFUSES an
    allocation instead of attempting it, and reports why (vz_llm_last_error);
  * a context that cannot fit is refused BEFORE running (max_context() is computed from the planner),
    with the reason, instead of being killed by the kernel;
  * when the context grows past the KV reservation, the reservation grows (doubling) and the expert cache
    shrinks to pay for it (vz_llm_resize_experts: cached experts kept, no flush) — logged;
  * prefill runs in chunks (default 64 tokens) so scratch stays bounded whatever the prompt length.
"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402
import vz_planner  # noqa: E402
from vz_planner import sizes_from_vzm  # noqa: E402

MB = 1 << 20
SCRATCH_BASE, SCRATCH_PER_TOKEN = 8 * MB, int(0.18 * MB)


class Refused(RuntimeError):
    pass


def scratch_bytes(T, all_logits, vocab):
    return SCRATCH_BASE + T * SCRATCH_PER_TOKEN + (T * vocab * 4 if all_logits else 0)


def safety_reserve(budget):
    return max(int(0.08 * budget), 32 * MB)


class BudgetEngine:
    def __init__(self, vzm, budget_bytes, calib_trace, t_batch, used_bytes, *, max_seq=4096, chunk=64,
                 initial_context=256, all_logits=False, safe_mode=False, io_threads=4, kv_type=0):
        self.budget, self.used, self.chunk = budget_bytes, used_bytes, chunk
        self.all_logits = all_logits
        self.trace, self.t_batch = calib_trace, {int(k): float(v) for k, v in t_batch.items()}
        self.reserve = max(int(0.12 * budget_bytes), 48 * MB) if safe_mode else safety_reserve(budget_bytes)
        self.log = []
        self.m = vz_lib.Model(vzm, mode=vz_lib.MODE_STREAM, max_seq=max_seq, io_threads=io_threads, ring=3, lazy=True)
        self.max_seq = max_seq
        h = self.m.h
        self.vocab = h.vocab
        if kv_type:
            self.m.set_kv(kv_type)                    # int8 KV + one scale per (position, kv head)
            self.kv_per_pos = 2 * h.n_layers * (h.n_kv * h.head_dim + h.n_kv * 4)
        else:
            self.kv_per_pos = 2 * h.n_layers * h.n_kv * h.head_dim * 4
        self.sz = sizes_from_vzm(vzm, ctx=1)
        self.curves, _ = vz_planner.expert_time_curve(calib_trace, self.t_batch, self.sz["n_experts"]) \
            if self.sz["n_experts"] else (None, None)
        self.scratch = scratch_bytes(self.chunk, all_logits, self.vocab)
        self.max_ctx = self.max_context()
        if self.max_ctx < 1:
            raise Refused(f"budget {budget_bytes / MB:.0f} MB cannot hold the model's minimum configuration")
        self.reserved = min(initial_context, self.max_ctx)
        self.plan = self._plan(self.reserved)
        engine_limit = self.budget - self.used - self.scratch - self.reserve
        self.m.set_mem_limit(engine_limit)
        self.m.set_kv_reserve(self.reserved)
        self.m.set_plan(self.plan["dense_resident"], self.plan["expert_slots"], self.plan["embd_resident"])
        self.m.preload()
        self.log.append(dict(event="open", budget_mb=budget_bytes / MB, reserve_mb=self.reserve / MB,
                             engine_limit_mb=engine_limit / MB, max_context=self.max_ctx, reserved=self.reserved,
                             slots=sum(self.plan["expert_slots"]), dense=sum(self.plan["dense_resident"])))

    # ----------------------------------------------------------------- planning
    def _plan(self, ctx):
        s = self.sz
        return vz_planner.plan(self.budget, self.used, s["dense"], s["expert"], s["embd"], s["head"], s["ring"],
                               ctx * self.kv_per_pos, self.scratch, self.trace, self.t_batch, s["n_experts"],
                               margin_bytes=self.reserve, curves=self.curves)

    def max_context(self):
        """largest KV reservation for which a plan exists (binary search on the planner's feasibility)"""
        lo, hi = 0, self.max_seq
        while lo < hi:
            mid = (lo + hi + 1) // 2
            try:
                self._plan(mid)
                lo = mid
            except ValueError:
                hi = mid - 1
        return lo

    def ensure_context(self, n):
        """make sure n KV positions are reserved; grow the reservation (and shrink caches) if needed"""
        if n <= self.reserved:
            return
        if n > self.max_ctx:
            reason = (f"refused: context {n} exceeds the maximum {self.max_ctx} that fits in "
                      f"{self.budget / MB:.0f} MB (KV {self.kv_per_pos / 1024:.0f} KB/position)")
            self.log.append(dict(event="refused", context=n, reason=reason))
            raise Refused(reason)
        new = min(max(n, 2 * self.reserved), self.max_ctx)
        t0 = time.perf_counter()
        p = self._plan(new)
        # order matters: release memory first (fewer expert slots, evicted dense layers), then reserve the KV,
        # then load what became resident. The C engine refuses any step that would exceed its limit.
        if self.sz["n_experts"]:
            self.m.resize_experts(p["expert_slots"])
        dense_changed = p["dense_resident"] != self.plan["dense_resident"] or p["embd_resident"] != self.plan["embd_resident"]
        if dense_changed:
            self.m.set_plan(p["dense_resident"], None, p["embd_resident"])
        self.m.set_kv_reserve(new)
        if dense_changed:
            self.m.preload()
        self.log.append(dict(event="kv_growth", from_positions=self.reserved, to_positions=new,
                             slots_before=sum(self.plan["expert_slots"]), slots_after=sum(p["expert_slots"]),
                             seconds=time.perf_counter() - t0))
        self.plan, self.reserved = p, new

    # ----------------------------------------------------------------- execution
    def forward(self, tokens, pos, all_logits=False):
        """chunked prefill + context check. Returns the last position's logits, or all positions' if asked."""
        self.ensure_context(pos + len(tokens))
        outs = []
        for c in range(0, len(tokens), self.chunk):
            part = tokens[c:c + self.chunk]
            outs.append(self.m.forward(part, pos + c, all_logits=all_logits))
        return np.concatenate(outs) if all_logits else outs[-1]

    def close(self):
        self.m.close()
