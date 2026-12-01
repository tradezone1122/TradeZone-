#!/usr/bin/env python3
"""VOID ZERO — ADAPTIVE MEMORY RESIDENCY ENGINE (phase 8, part A).

The static planner (vz_planner.plan) decides once, from a calibration trace. The adaptive controller keeps
the same objective (predicted storage time per decoded token, measured read costs) but re-estimates it
while the model runs, from what the engine actually does:

  inputs every `window` tokens  : the engine's online expert-selection trace (vz_llm_trace_read), the runtime
                                  monitor (per-layer hits/misses, synchronous read time, read latency, KV use)
  per-layer miss curves         : recomputed from a blend of the recent trace and the prior (calibration)
                                  trace; the weight of the recent trace grows with the tokens observed
  cost scale                    : EMA of (measured synchronous expert-read time) / (time the model predicted
                                  for the same misses) -> tracks a disk that got faster/slower
  decision                      : vz_planner.plan() on the blended curves for the current budget

Anti-oscillation (all must hold before memory is moved):
  * at least `min_interval` tokens since the last applied change,
  * predicted gain >= max(min_gain_rel x current, min_gain_abs) seconds per token (after cost scaling),
  * at most `max_move_frac` of the expert slots move per change (partial step toward the target),
  * dense-layer residency changes only if the predicted gain also pays back the reload within `payback`
    tokens.
A budget change (memory pressure) is applied immediately, without hysteresis, BEFORE the caller lowers the
real limit. Moving expert slots uses vz_llm_resize_experts: cached experts of a layer are kept (most recently
used first), nothing is re-read just because of a replan. Every decision is logged with its numbers.
"""
import time
from collections import OrderedDict

import numpy as np

import vz_planner


def fast_curves(trace, t_batch, max_slots, exact_below=8):
    """Per-layer predicted expert-read seconds per token for slots 1..max_slots.
    s >= exact_below: LRU stack distances (one pass, all sizes at once); s < exact_below: the exact simulator
    of the engine's chunked policy (chunks smaller than the token's 8 experts behave differently)."""
    tb = np.zeros(9)
    for k, v in t_batch.items():
        tb[int(k)] = float(v)
    T, L, K = trace.shape
    S = np.arange(1, max_slots + 1)
    curves = []
    for l in range(L):
        last = np.full(max_slots, -1, dtype=np.int64)
        D = np.empty((T, K), dtype=np.int64)
        for t in range(T):
            sel = trace[t, l]
            le = last[sel]
            D[t] = np.where(le < 0, 1 << 30, (last[None, :] > le[:, None]).sum(1))
            last[sel] = t
        miss = (D[:, :, None] >= S[None, None, :]).sum(1)                 # [T][S]
        cost = tb[np.minimum(miss, 8)] + (miss > 8) * tb[8]
        c = [None] + list(cost.mean(0))
        for s in range(1, min(exact_below, max_slots + 1)):
            sim = vz_planner.simulate_layer(trace[:, l, :], s)
            c[s] = sum(vz_planner.chunk_time(n, {int(k): float(v) for k, v in t_batch.items()}) for tok in sim for n in tok) / T
        curves.append(c)
    return curves


class AdaptiveController:
    def __init__(self, model, budget_bytes, used_bytes, sizes, prior_trace, t_batch, *, window=32,
                 recent_tokens=192, prior_weight_tokens=64, min_interval=64, min_gain_rel=0.05,
                 min_gain_abs=0.001, max_move_frac=0.25, payback=256, adapt=True, drift_threshold=0.25):
        self.m, self.budget, self.used, self.sz = model, budget_bytes, used_bytes, sizes
        self.prior = prior_trace
        self.t_batch = {int(k): float(v) for k, v in t_batch.items()}
        self.window, self.recent_n, self.prior_w = window, recent_tokens, prior_weight_tokens
        self.min_interval, self.g_rel, self.g_abs = min_interval, min_gain_rel, min_gain_abs
        self.max_move, self.payback, self.adapt = max_move_frac, payback, adapt
        self.drift_thr = drift_threshold
        E = sizes["n_experts"]
        self.prior_curves = fast_curves(prior_trace, self.t_batch, E)
        self.recent = np.zeros((0,) + prior_trace.shape[1:], dtype=np.int16)
        self.tokens = 0
        self.since_change = 1 << 30
        self.scale = 1.0
        self.log = []
        self.planned_hist = self._hist(prior_trace)
        self.plan = self._plan(self.prior_curves)
        self.apply(self.plan["dense_resident"], self.plan["expert_slots"], self.plan["embd_resident"], full=True)
        if self.adapt:
            model.trace_enable(4 * window)
        self._mon = model.monitor()

    # ---------------------------------------------------------------- planning
    def _plan(self, curves):
        s = self.sz
        return vz_planner.plan(self.budget, self.used, s["dense"], s["expert"], s["embd"], s["head"], s["ring"],
                               s["kv"], s["scratch"], self.prior, self.t_batch, s["n_experts"], curves=curves)

    def _blend(self):
        if not len(self.recent):
            return self.prior_curves
        rc = fast_curves(self.recent, self.t_batch, self.sz["n_experts"])
        a = len(self.recent) / (len(self.recent) + self.prior_w)
        return [[None] + [a * r + (1 - a) * p for r, p in zip(rl[1:], pl[1:])] for rl, pl in zip(rc, self.prior_curves)]

    def _hist(self, tr):
        """per-layer expert-usage distribution (L x E): the workload signature used for drift detection"""
        E = self.sz["n_experts"]
        h = np.zeros((tr.shape[1], E))
        for l in range(tr.shape[1]):
            h[l] = np.bincount(tr[:, l, :].ravel().astype(np.int64), minlength=E)
        return h / np.maximum(h.sum(1, keepdims=True), 1)

    def resync(self):
        """call after the caller reset the engine's counters"""
        self._mon = self.m.monitor()

    @staticmethod
    def _predict(curves, slots):
        return sum(curves[l][slots[l]] for l in range(len(slots)))

    def apply(self, dense, slots, embd, full=False):
        cur = getattr(self, "cur", None)
        if full or cur is None or list(dense) != cur["dense"] or embd != cur["embd"]:
            self.m.set_plan(dense, slots, embd)
            self.m.preload()
        else:
            self.m.resize_experts(slots)
        self.cur = dict(dense=list(dense), slots=list(slots), embd=int(embd))

    # ---------------------------------------------------------------- runtime
    def set_budget(self, budget_bytes, reason="external"):
        """Memory pressure / relief: re-plan now (no hysteresis) and apply before the limit changes."""
        t0 = time.perf_counter()
        self.budget = budget_bytes
        p = self._plan(self._blend())
        self.apply(p["dense_resident"], p["expert_slots"], p["embd_resident"])
        self.log.append(dict(token=self.tokens, event="budget", reason=reason, budget_mb=budget_bytes / 2**20,
                             slots=sum(p["expert_slots"]), dense=sum(p["dense_resident"]),
                             planned_mb=p["planned_bytes"] / 2**20, plan_s=time.perf_counter() - t0))
        self.since_change = 0

    def step(self, n_tokens=1):
        """Call after every forward of a decode step (n_tokens = tokens processed)."""
        self.tokens += n_tokens
        self.since_change += n_tokens
        if not self.adapt or self.tokens % self.window:
            return
        t0 = time.perf_counter()
        new = self.m.trace_read()
        mon = self.m.monitor()
        if len(new):
            self.recent = np.concatenate([self.recent, new])[-self.recent_n:]
        # cost calibration: measured seconds per synchronous expert read vs the micro-benchmark's t_batch
        d_time = float(mon["layers"]["expert_load_s"].sum() - self._mon["layers"]["expert_load_s"].sum())
        d_miss = float(mon["layers"]["expert_misses"].sum() - self._mon["layers"]["expert_misses"].sum())
        self._mon = mon
        if d_miss >= 8 and d_time > 0:
            per_chunk = d_miss / max(self.window * len(self.cur["slots"]), 1)     # misses per (token, layer)
            pb = int(min(8, max(1, round(per_chunk))))
            self.scale = 0.7 * self.scale + 0.3 * ((d_time / d_miss) / (self.t_batch[pb] / pb))
        # drift detection: re-plan only if the expert-usage distribution moved since the last planning
        drift = float(0.5 * np.abs(self._hist(self.recent) - self.planned_hist).sum(1).mean()) if len(self.recent) else 0.0
        if drift < self.drift_thr:
            self.log.append(dict(token=self.tokens, event="replan", applied=False, drift=drift, scale=self.scale,
                                 reason=f"workload unchanged (drift {drift:.3f} < {self.drift_thr})",
                                 plan_s=time.perf_counter() - t0))
            return
        curves = self._blend()
        cur_t = self._predict(curves, self.cur["slots"]) + self._dense_cost(self.cur["dense"])
        p = self._plan(curves)
        tgt_t = p["predicted_disk_s_per_token"]
        gain = (cur_t - tgt_t) * self.scale
        rec = dict(token=self.tokens, event="replan", current_s=cur_t * self.scale, target_s=tgt_t * self.scale,
                   gain_s=gain, scale=self.scale, drift=drift, plan_s=0.0, applied=False, reason="")
        if self.since_change < self.min_interval:
            rec["reason"] = f"stability: {self.since_change} < {self.min_interval} tokens since last change"
        elif gain < max(self.g_rel * cur_t * self.scale, self.g_abs):
            rec["reason"] = f"gain {gain * 1e3:.2f} ms/token below threshold"
            self.planned_hist = self._hist(self.recent)     # evaluated for this workload: no need to re-plan
        else:
            dense_changes = sum(a != b for a, b in zip(p["dense_resident"], self.cur["dense"]))
            reload = dense_changes * max(self.sz["dense"]) / (4 * self.sz["expert"] / self.t_batch[4])
            if dense_changes and gain * self.payback < reload:
                rec["reason"] = f"dense change does not pay back its reload ({reload * 1e3:.0f} ms) in {self.payback} tokens"
            else:
                old = list(self.cur["slots"])
                slots = self._step_toward(old, p["expert_slots"])
                self.apply(p["dense_resident"] if dense_changes else self.cur["dense"], slots, p["embd_resident"])
                rec.update(applied=True, reason="gain above threshold",
                           moved_slots=int(sum(abs(x - y) for x, y in zip(slots, old)) // 2), slots=list(slots))
                self.since_change = 0
                self.planned_hist = self._hist(self.recent)
        rec["plan_s"] = time.perf_counter() - t0
        self.log.append(rec)

    def _dense_cost(self, dense):
        bw = 4 * self.sz["expert"] / self.t_batch[4]
        return sum(b / bw for b, r in zip(self.sz["dense"], dense) if not r)

    def _step_toward(self, cur, tgt):
        """Move at most max_move_frac of the slots: shrink the layers that lose most, grow those that gain."""
        total = sum(cur)
        budget_moves = max(1, int(self.max_move * total))
        diff = [t - c for c, t in zip(cur, tgt)]
        give = sum(-d for d in diff if d < 0)
        take = sum(d for d in diff if d > 0)
        f = min(1.0, budget_moves / max(give, take, 1))
        new = [c + int(np.floor(d * f)) if d > 0 else c - int(np.floor(-d * f)) for c, d in zip(cur, diff)]
        # keep the total within the target total (budget) and every layer >= 1
        while sum(new) > sum(tgt):
            i = int(np.argmax([n - t for n, t in zip(new, tgt)]))
            new[i] -= 1
        return [max(1, n) for n in new]

    def summary(self):
        applied = [r for r in self.log if r.get("applied")]
        return dict(replans=len([r for r in self.log if r["event"] == "replan"]), applied=len(applied),
                    budget_events=len([r for r in self.log if r["event"] == "budget"]),
                    planning_s_total=sum(r["plan_s"] for r in self.log),
                    planning_s_mean=float(np.mean([r["plan_s"] for r in self.log])) if self.log else 0.0)
