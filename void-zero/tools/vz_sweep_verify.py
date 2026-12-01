#!/usr/bin/env python3
"""VOID ZERO — A4 Sweep-Verify (greedy speculative decoding) on OLMoE with an OLMo-1B draft.

    python3 tools/vz_sweep_verify.py --target olmoe-q4.vzm --draft olmo-1b-q4.vzm --calib <calibration.json> \
        --target-budget-mb 1024 --ks 1 2 3 4 6 --prompts <ids.npy> ... --gen 48 --out results/phase7b/sweep_verify.json

Per sweep: the draft (same tokenizer, RAM mode) proposes k tokens greedily; the target runs ONE forward over
[last, d1..dk] (k+1 positions, its weights/experts streamed once for the whole batch) and accepts the longest
prefix with argmax(target) == draft token, plus the target's own next token. This is lossless for greedy
decoding: the output must equal plain greedy target decoding token for token (checked).
The target runs in stream mode with the residency plan the planner picks for --target-budget-mb, so the
baseline (plain decoding) and Sweep-Verify use the identical target memory configuration.
Measured: accepted tokens per sweep, per-draft-token acceptance, target sweep time vs single-token step
time, bytes read per sweep (MoE: the k+1 tokens select a UNION of experts), draft time, end-to-end tok/s.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402
import vz_planner  # noqa: E402
from vz_import import read_vzm  # noqa: E402


def open_target(path, calib, budget_mb, max_seq):
    cal = json.load(open(calib))
    trace = np.load(calib.replace(".json", ".trace.npz"))["trace"]
    m = vz_lib.Model(path, mode=vz_lib.MODE_STREAM, max_seq=max_seq, io_threads=4, ring=3, lazy=True)
    L, E = m.h.n_layers, m.h.n_experts
    dense, exp_b = m.layer_bytes()
    _, ents = read_vzm(path)
    ent = {e["name"]: e for e in ents}

    def region(e):
        return (e["offset"] + e["nbytes"] + 4095) // 4096 * 4096 - e["offset"] // 4096 * 4096
    p = vz_planner.plan(budget_mb << 20, 64 << 20, dense, exp_b, region(ent["tok_embd"]),
                        region(ent["lm_head"]) + region(ent["out_norm"]), 3 * max(dense),
                        int(m.stats()["kv_cache_bytes"]), 48 << 20, trace, cal["t_batch"], E)
    m.set_plan(p["dense_resident"], p["expert_slots"], p["embd_resident"])
    m.preload()
    return m, p


def plain(target, ids, gen):
    lg = target.forward(ids, 0)
    pos, out, steps = len(ids), [], []
    for _ in range(gen):
        t = int(np.argmax(lg))
        out.append(t)
        target.reset_stats()
        t0 = time.perf_counter()
        lg = target.forward([t], pos)
        steps.append((time.perf_counter() - t0, target.stats()["bytes_read"], target.stats()["expert_touched_bytes"]))
        pos += 1
    return out, steps


def sweep_verify(target, draft, ids, gen, k):
    tl = target.forward(ids, 0)                 # target: prompt
    draft.forward(ids, 0)                       # draft: same prompt (its own KV cache)
    pos = len(ids)                              # number of tokens in both caches
    out = [int(np.argmax(tl))]                  # first token comes from the target (no draft yet)
    sweeps = []
    while len(out) < gen:
        # draft proposes k tokens after out[-1]
        t0 = time.perf_counter()
        props, dpos, last = [], pos, out[-1]
        for _ in range(k):
            dl = draft.forward([last], dpos)
            dpos += 1
            last = int(np.argmax(dl))
            props.append(last)
        t_draft = time.perf_counter() - t0
        # target verifies [out[-1], d1..dk] in ONE forward (k+1 positions)
        target.reset_stats()
        t1 = time.perf_counter()
        vl = target.forward([out[-1]] + props, pos, all_logits=True)
        t_sweep = time.perf_counter() - t1
        st = target.stats()
        acc = 0
        while acc < k and int(np.argmax(vl[acc])) == props[acc]:
            acc += 1
        new = props[:acc] + [int(np.argmax(vl[acc]))]      # accepted drafts + target's own next token
        out.extend(new)
        # invariant: both KV caches hold positions [0, pos) and out[-1] is the next token to feed.
        # The draft was fed [prev, d1..d_{k-1}]; if all k drafts were accepted, d_k is not yet in its cache.
        if acc == k:
            t2 = time.perf_counter()
            draft.forward([props[-1]], pos + k)
            t_draft += time.perf_counter() - t2
        pos += acc + 1                                      # stale positions >= pos are overwritten later
        sweeps.append(dict(accepted=acc, emitted=len(new), t_draft=t_draft, t_sweep=t_sweep,
                           bytes=st["bytes_read"], expert_touched=st["expert_touched_bytes"]))
    return out[:gen], sweeps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--draft", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--target-budget-mb", type=int, default=1024)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 2, 3, 4, 6])
    ap.add_argument("--prompts", nargs="+", required=True)
    ap.add_argument("--gen", type=int, default=48)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    max_seq = 64 + a.gen + 16
    target, plan = open_target(a.target, a.calib, a.target_budget_mb, max_seq)
    draft = vz_lib.Model(a.draft, mode=vz_lib.MODE_RAM, max_seq=max_seq)
    res = dict(target=os.path.basename(a.target), draft=os.path.basename(a.draft),
               target_budget_mb=a.target_budget_mb, plan_expert_slots=sum(plan["expert_slots"]),
               plan_dense_resident=sum(plan["dense_resident"]), runs=[])
    for pf in a.prompts:
        ids = np.load(pf)[:64].tolist()
        # warm the expert cache identically for both methods: one plain run first (not measured)
        plain(target, ids, 8)
        t0 = time.perf_counter()
        ref, steps = plain(target, ids, a.gen)
        t_plain = time.perf_counter() - t0
        base_step = float(np.median([s[0] for s in steps]))
        base_bytes = float(np.mean([s[1] for s in steps]))
        base_touch = float(np.mean([s[2] for s in steps]))
        run = dict(prompt=os.path.basename(pf), plain_tok_s=a.gen / t_plain, plain_step_s_median=base_step,
                   plain_bytes_per_step=base_bytes, plain_expert_touched_per_step=base_touch, ks={})
        for k in a.ks:
            plain(target, ids, 8)                       # same warm-up before every measurement
            t0 = time.perf_counter()
            out, sw = sweep_verify(target, draft, ids, a.gen, k)
            t_total = time.perf_counter() - t0
            identical = out == ref[:len(out)]
            acc = np.array([s["accepted"] for s in sw])
            emit = np.array([s["emitted"] for s in sw])
            r = dict(k=k, lossless_identical_to_greedy=bool(identical), sweeps=len(sw),
                     tokens_per_sweep=float(emit.mean()), accepted_drafts_per_sweep=float(acc.mean()),
                     draft_acceptance_rate=float(acc.sum() / (k * len(sw))),
                     sweep_s_median=float(np.median([s["t_sweep"] for s in sw])),
                     sweep_time_vs_single_step=float(np.median([s["t_sweep"] for s in sw]) / base_step),
                     bytes_per_sweep=float(np.mean([s["bytes"] for s in sw])),
                     expert_touched_per_sweep=float(np.mean([s["expert_touched"] for s in sw])),
                     draft_s_per_sweep=float(np.mean([s["t_draft"] for s in sw])),
                     tok_s=len(out) / t_total, speedup_vs_plain=(len(out) / t_total) / (a.gen / t_plain))
            run["ks"][str(k)] = r
            print(f"{os.path.basename(pf)} k={k}: tokens/sweep={r['tokens_per_sweep']:.2f} "
                  f"accept={r['draft_acceptance_rate']:.2f} sweep/step={r['sweep_time_vs_single_step']:.2f} "
                  f"bytes/sweep={r['bytes_per_sweep'] / 1e6:.0f}MB (plain {base_bytes / 1e6:.0f}) "
                  f"draft={r['draft_s_per_sweep'] * 1e3:.0f}ms tok/s={r['tok_s']:.2f} vs plain {a.gen / t_plain:.2f} "
                  f"identical={identical}", flush=True)
        res["runs"].append(run)
        json.dump(res, open(a.out, "w"), indent=1)
    target.close()
    draft.close()


if __name__ == "__main__":
    main()
