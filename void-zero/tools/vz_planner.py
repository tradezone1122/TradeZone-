#!/usr/bin/env python3
"""VOID MEMORY RESIDENCY PLANNER — decides what lives in RAM for a given memory budget.

Inputs (all measured, see tools/vz_profile.py):
  budget_bytes          total RAM allowed (e.g. the cgroup limit)
  used_bytes            memory already used by the process when planning (interpreter, libraries)
  sizes                 dense bytes of every layer, expert-block bytes, embedding / LM-head bytes,
                        ring bytes (R x largest dense layer), KV-cache bytes, compute scratch bytes
  trace                 real expert selections [tokens][layers][k] -> expert usage frequency and, by
                        simulating the engine's exact cache policy, the miss pattern for every cache size
  t_batch[p]            measured seconds to read p expert blocks concurrently (storage cost)
Decision:
  dense_resident[l], expert_slots[l] (>= 1), embd_resident, and the resulting predicted disk time/token.

Method: every candidate allocation is scored by the PREDICTED STORAGE TIME PER DECODED TOKEN:
  experts : per layer, the trace is replayed through a simulator of the engine's cache (per-layer LRU,
            requests processed in chunks of `slots`, victims never taken from the current chunk);
            each chunk with n misses costs t_batch[min(n, 8)] (+ more batches if n > 8)
  dense   : a streamed layer costs its bytes at the measured 4-way concurrent read bandwidth
  embd    : a non-resident embedding costs one small read per token
Greedy on marginal time saved per byte (expert increments may jump several slots, so non-concave
miss curves are handled), until the budget is used. No fixed split between experts and dense layers.
"""
import json
from collections import OrderedDict

import numpy as np


def simulate_layer(trace_l, slots):
    """Replay one layer's selections through the engine's policy; return per-token list of chunk misses."""
    cache = OrderedDict()           # key -> None, order = recency (last = most recent)
    out = []
    for sel in trace_l:
        needed = sorted(set(int(x) for x in sel))
        per_tok = []
        for c0 in range(0, len(needed), slots):
            chunk = needed[c0:c0 + slots]
            cs, miss = set(chunk), 0
            for e in chunk:
                if e in cache:
                    cache.move_to_end(e)
                    continue
                miss += 1
                if len(cache) >= slots:
                    victim = next(k for k in cache if k not in cs)
                    del cache[victim]
                cache[e] = None
            per_tok.append(miss)
        out.append(per_tok)
    return out


def chunk_time(n, t_batch):
    if n == 0:
        return 0.0
    full, rest = divmod(n, 8)
    return full * t_batch[8] + (t_batch[rest] if rest else 0.0)


def expert_time_curve(trace, t_batch, max_slots):
    """curve[l][s] = predicted expert-read seconds per token at layer l with s slots (s = 1..max_slots)."""
    T, L, _ = trace.shape
    curves, misses = [], []
    for l in range(L):
        c, mi = [None], [None]
        for s in range(1, max_slots + 1):
            sim = simulate_layer(trace[:, l, :], s)
            c.append(sum(chunk_time(n, t_batch) for tok in sim for n in tok) / T)
            mi.append(sum(sum(tok) for tok in sim) / T)
        curves.append(c)
        misses.append(mi)
    return curves, misses


def plan(budget_bytes, used_bytes, dense_bytes, expert_bytes, embd_bytes, head_bytes, ring_bytes, kv_bytes,
         scratch_bytes, trace, t_batch, n_experts, margin_bytes=24 << 20, curves=None, tied=False):
    t_batch = {int(k): float(v) for k, v in t_batch.items()}
    L = len(dense_bytes)
    if curves is None:
        curves, _ = expert_time_curve(trace, t_batch, n_experts)
    bw4 = 4 * expert_bytes / t_batch[4]                       # measured 4-way concurrent read bandwidth
    dense_cost = [b / bw4 for b in dense_bytes]
    embd_cost = 3 * t_batch[1] * 4096 / expert_bytes            # three 4 KiB reads, scaled from measured latency

    fixed = used_bytes + head_bytes + kv_bytes + scratch_bytes + margin_bytes
    avail = budget_bytes - fixed
    best = None
    # evaluate both regimes: (A) at least one layer streamed -> ring needed; (B) all dense resident -> no ring
    for all_resident in (False, True):
        mem = avail - (0 if all_resident else ring_bytes) - L * expert_bytes   # 1 slot per layer is mandatory
        dres = [all_resident] * L
        if all_resident:
            mem -= sum(dense_bytes)
        if mem < 0:
            continue
        slots = [1] * L
        embd = tied
        while True:
            cands = []
            if not all_resident:
                for l in range(L):
                    if not dres[l] and dense_bytes[l] <= mem:
                        cands.append((dense_cost[l] / dense_bytes[l], "dense", l, None))
            for l in range(L):
                s = slots[l]
                bestr = None
                for s2 in range(s + 1, n_experts + 1):
                    cost = (s2 - s) * expert_bytes
                    if cost > mem:
                        break
                    gain = curves[l][s] - curves[l][s2]
                    if gain > 0 and (bestr is None or gain / cost > bestr[0]):
                        bestr = (gain / cost, s2)
                if bestr:
                    cands.append((bestr[0], "exp", l, bestr[1]))
            if not embd and embd_bytes <= mem:
                cands.append((embd_cost / embd_bytes, "embd", None, None))
            if not cands:
                break
            r, kind, l, s2 = max(cands, key=lambda c: c[0])
            if r <= 0:
                break
            if kind == "dense":
                dres[l] = True
                mem -= dense_bytes[l]
            elif kind == "exp":
                mem -= (s2 - slots[l]) * expert_bytes
                slots[l] = s2
            else:
                embd = True
                mem -= embd_bytes
        t_exp = sum(curves[l][slots[l]] for l in range(L))
        t_dense = sum(dense_cost[l] for l in range(L) if not dres[l])
        t_emb = 0.0 if embd else embd_cost
        total = t_exp + t_dense + t_emb
        mem_used = (fixed + (0 if all(dres) else ring_bytes) + sum(b for b, r_ in zip(dense_bytes, dres) if r_)
                    + sum(slots) * expert_bytes + (embd_bytes if (embd and not tied) else 0))
        cand = dict(dense_resident=[int(x) for x in dres], expert_slots=slots, embd_resident=int(embd),
                    predicted_disk_s_per_token=total, predicted_expert_s=t_exp, predicted_dense_s=t_dense,
                    predicted_embd_s=t_emb, planned_bytes=int(mem_used), budget_bytes=int(budget_bytes),
                    breakdown=dict(used_at_plan=int(used_bytes), lm_head=int(head_bytes), kv=int(kv_bytes),
                                   scratch=int(scratch_bytes), margin=int(margin_bytes),
                                   ring=int(0 if all(dres) else ring_bytes),
                                   dense=int(sum(b for b, r_ in zip(dense_bytes, dres) if r_)),
                                   experts=int(sum(slots) * expert_bytes),
                                   embedding=int(embd_bytes if (embd and not tied) else 0)),
                    regime="all-dense-resident" if all_resident else "mixed")
        if best is None or cand["predicted_disk_s_per_token"] < best["predicted_disk_s_per_token"]:
            best = cand
    if best is None:
        raise ValueError(f"budget too small: need at least {(fixed + L * expert_bytes + ring_bytes) / 2**20:.0f} MiB")
    return best


def baseline_plan(budget_bytes, used_bytes, dense_bytes, expert_bytes, embd_bytes, head_bytes, ring_bytes, kv_bytes,
                  scratch_bytes, n_experts, margin_bytes=24 << 20):
    """The PREVIOUS engine policy (phase 7), for before/after comparison under the same budget:
    every dense layer streamed, embedding resident, the largest UNIFORM per-layer expert cache that fits."""
    L = len(dense_bytes)
    avail = budget_bytes - (used_bytes + head_bytes + kv_bytes + scratch_bytes + margin_bytes + ring_bytes + embd_bytes)
    per = int(avail // (L * expert_bytes))
    if per < 1:
        raise ValueError("budget too small for the baseline policy")
    per = min(per, n_experts)
    return dict(dense_resident=[0] * L, expert_slots=[per] * L, embd_resident=1,
                planned_bytes=int(budget_bytes - avail + per * L * expert_bytes), budget_bytes=int(budget_bytes),
                regime="baseline (phase 7 policy)")


def sizes_from_vzm(path, ctx=128, ring=3, scratch=48 << 20):
    """Component sizes read from the VZM tensor table (no model load)."""
    import struct
    from vz_import import HDR_FMT, read_vzm
    _, ents = read_vzm(path)
    with open(path, "rb") as f:
        h = struct.unpack_from(HDR_FMT, f.read(4096))
    L, nkv, hd, E = h[8], h[11], h[12], h[23]

    def region(lo, hi):
        return (hi + 4095) // 4096 * 4096 - lo // 4096 * 4096
    dense = []
    for l in range(L):
        es = [e for e in ents if e["layer"] == l and ".exp." not in e["name"]]
        dense.append(region(min(e["offset"] for e in es), max(e["offset"] + e["nbytes"] for e in es)))
    ex = [e for e in ents if e["name"].startswith("blk.0.exp.0.")]
    expert = region(min(e["offset"] for e in ex), max(e["offset"] + e["nbytes"] for e in ex)) if ex else 0
    ent = {e["name"]: e for e in ents}
    reg = lambda n: region(ent[n]["offset"], ent[n]["offset"] + ent[n]["nbytes"]) if n in ent else 0
    return dict(dense=dense, expert=expert, embd=reg("tok_embd"), head=reg("lm_head") + reg("out_norm"),
                ring=ring * max(dense), kv=2 * L * ctx * nkv * hd * 4, scratch=scratch, n_experts=E)


if __name__ == "__main__":
    import argparse
    import os
    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    ap = argparse.ArgumentParser(description="print the plan for several budgets (no model execution)")
    ap.add_argument("--calib", required=True)
    ap.add_argument("--vzm", required=True)
    ap.add_argument("--used-mb", type=int, default=64, help="memory already used by the process when planning")
    ap.add_argument("--budgets", type=int, nargs="+", default=[512, 768, 1024, 1536, 2048, 4096, 6144])
    a = ap.parse_args()
    cal = json.load(open(a.calib))
    trace = np.load(a.calib.replace(".json", ".trace.npz"))["trace"]
    sz = sizes_from_vzm(a.vzm)
    curves, _ = expert_time_curve(trace, {int(k): v for k, v in cal["t_batch"].items()}, sz["n_experts"])
    for b in a.budgets:
        p = plan(b << 20, a.used_mb << 20, sz["dense"], sz["expert"], sz["embd"], sz["head"], sz["ring"],
                 sz["kv"], sz["scratch"], trace, cal["t_batch"], sz["n_experts"], curves=curves)
        print(f"{b:5d} MB  {p['regime']:<20} dense_resident={sum(p['dense_resident'])}/{len(p['dense_resident'])} "
              f"expert_slots={sum(p['expert_slots'])} {p['expert_slots']} embd_in_ram={p['embd_resident']} "
              f"predicted_disk={p['predicted_disk_s_per_token'] * 1e3:.0f} ms/token")
