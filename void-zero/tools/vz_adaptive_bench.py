#!/usr/bin/env python3
"""VOID ZERO — Static vs Adaptive residency under a real cgroup limit, on a sequence of workloads.

    # 1) reference (RAM mode, no limit): per-step logits fingerprints for the same token sequence
    python3 tools/vz_adaptive_bench.py --make-reference --vzm m.vzm --segments a.npy b.npy ... --out ref.json
    # 2) measured runs
    python3 tools/vz_adaptive_bench.py --vzm m.vzm --calib calib.json --budget-mb 1024 --policy adaptive \
        --segments a.npy b.npy ... --reference ref.json [--pressure 2:1024] --out run.json

Each segment is an independent context: prefill `--prefill` tokens, then `--steps` single-token decode steps
TEACHER-FORCED with the segment's real next tokens (so every policy sees the identical token stream and the
model's next-token log-likelihood gives a perplexity for free). At every step the logits are fingerprinted
(BLAKE2b of the raw float32 bytes) and compared with the reference -> exact logits equality is checked at
every single step, not sampled.
--pressure K:MB : before segment K the budget changes to MB.
  * lower budget (pressure): the adaptive controller re-plans and SHRINKS first, then the runner lowers the
    cgroup limit; the static policy does not react and the runner still tries to lower the limit.
  * higher budget (relief): the runner raises the limit first; the adaptive controller then grows.
  Every limit change is verified by reading the limit back (cgroup v1 refuses to go below the memory in use).
"""
import argparse
import hashlib
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def set_limit(cg_dir, new):
    """change a cgroup-v1 limit keeping memory.limit <= memsw.limit at every moment; verified by reading back"""
    mem, memsw = os.path.join(cg_dir, "memory.limit_in_bytes"), os.path.join(cg_dir, "memory.memsw.limit_in_bytes")
    cur = int(open(mem).read())
    order = (memsw, mem) if new > cur else (mem, memsw)
    err = ""
    for f in order:
        if not os.path.exists(f):
            continue
        try:
            with open(f, "w") as fh:
                fh.write(str(new))
        except OSError as e:
            err = f"{os.path.basename(f)}: {e}"
            break
    ok = int(open(mem).read()) == new
    return ok, err


def fingerprint(lg):
    return hashlib.blake2b(lg.tobytes(), digest_size=12).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vzm", required=True)
    ap.add_argument("--calib")
    ap.add_argument("--segments", nargs="+", required=True)
    ap.add_argument("--prefill", type=int, default=32)
    ap.add_argument("--steps", type=int, default=128)
    ap.add_argument("--budget-mb", type=int)
    ap.add_argument("--policy", choices=["static", "adaptive"], default="adaptive")
    ap.add_argument("--window", type=int, default=64)
    ap.add_argument("--pressure", help="K:MB budget change before segment K (0-based)")
    ap.add_argument("--reference")
    ap.add_argument("--make-reference", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if not a.make_reference:
        import vz_budget
        vz_budget.CG = "/sys/fs/cgroup/memory/vz_adaptive"
        vz_budget.enter_cgroup(a.budget_mb)
    import numpy as np
    import vz_lib
    max_seq = a.prefill + a.steps + 4
    segs = [np.load(f)[:a.prefill + a.steps + 1].tolist() for f in a.segments]

    if a.make_reference:
        m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_RAM, max_seq=max_seq)
        ref = []
        for ids in segs:
            m.forward(ids[:a.prefill], 0)
            ref.append([fingerprint(m.forward([ids[a.prefill + i]], a.prefill + i)) for i in range(a.steps)])
        m.close()
        json.dump(dict(segments=a.segments, prefill=a.prefill, steps=a.steps, fingerprints=ref), open(a.out, "w"))
        return

    import vz_adaptive
    import vz_budget
    from vz_planner import sizes_from_vzm
    CG = vz_budget.CG
    cal = json.load(open(a.calib))
    prior = np.load(a.calib.replace(".json", ".trace.npz"))["trace"]
    ref = json.load(open(a.reference))["fingerprints"]
    used = vz_budget.cg("memory.usage_in_bytes")
    m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_STREAM, max_seq=max_seq, io_threads=4, ring=3, lazy=True)
    sz = sizes_from_vzm(a.vzm, ctx=max_seq)
    ctl = vz_adaptive.AdaptiveController(m, a.budget_mb << 20, used, sz, prior, cal["t_batch"], window=a.window,
                                         adapt=(a.policy == "adaptive"))
    res = dict(policy=a.policy, budget_mb=a.budget_mb, segments=[os.path.basename(s) for s in a.segments],
               initial_plan=dict(slots=ctl.cur["slots"], dense=sum(ctl.cur["dense"]), embd=ctl.cur["embd"]), runs=[])
    press = tuple(map(int, a.pressure.split(":"))) if a.pressure else None
    for si, ids in enumerate(segs):
        ev = None
        if press and si == press[0]:
            new = press[1] << 20
            grow = new > vz_budget.cg("memory.limit_in_bytes")
            if a.policy == "adaptive" and not grow:
                ctl.set_budget(new, reason="memory pressure")          # shrink FIRST, then lower the limit
            ok, err = set_limit(CG, new)
            if a.policy == "adaptive" and grow:
                if ok:
                    ctl.set_budget(new, reason="memory relief")         # raise the limit FIRST, then grow
                else:
                    err += " (adaptive did not grow: limit unchanged)"
            ev = dict(new_budget_mb=press[1], limit_applied=ok, error=err,
                      limit_now_mb=vz_budget.cg("memory.limit_in_bytes") / 2**20,
                      usage_mb=vz_budget.cg("memory.usage_in_bytes") / 2**20)
        m.forward(ids[:a.prefill], 0)
        ctl.step(a.prefill)
        m.reset_stats()
        m.monitor_reset()
        ctl.resync()
        nll, same = 0.0, 0
        log0 = len(ctl.log)
        t0 = time.perf_counter()
        for i in range(a.steps):
            lg = m.forward([ids[a.prefill + i]], a.prefill + i)
            same += fingerprint(lg) == ref[si][i]
            row = lg.astype(np.float64)
            mx = row.max()
            nll += float(np.log(np.exp(row - mx).sum()) + mx - row[ids[a.prefill + i + 1]])
            ctl.step(1)
        dt = time.perf_counter() - t0
        st, mon = m.stats(), m.monitor()
        plan_s = sum(r["plan_s"] for r in ctl.log[log0:])
        hits, miss = st["expert_hits"], st["expert_misses"]
        res["runs"].append(dict(
            segment=os.path.basename(a.segments[si]), pressure_event=ev, steps=a.steps, tok_s=a.steps / dt,
            tok_s_excl_planning=a.steps / max(dt - plan_s, 1e-9), planning_s=plan_s,
            disk_bytes_per_token=st["bytes_read"] / a.steps, expert_hit_rate=hits / max(hits + miss, 1),
            io_wait_share=st["io_wait_s"] / dt, mean_read_latency_ms=1e3 * mon["read_latency_sum_s"] / max(mon["reads"], 1),
            max_read_latency_ms=1e3 * mon["read_latency_max_s"], ppl=float(np.exp(nll / a.steps)),
            logits_identical_steps=same, slots_end=[int(x) for x in mon["layers"]["expert_slots"]],
            mem_expert_mb=st["mem_expert_bytes"] / 2**20, mem_dense_mb=st["mem_dense_bytes"] / 2**20,
            cgroup_max_mb=vz_budget.cg("memory.max_usage_in_bytes") / 2**20,
            cgroup_usage_mb=vz_budget.cg("memory.usage_in_bytes") / 2**20,
            cgroup_limit_mb=vz_budget.cg("memory.limit_in_bytes") / 2**20,
            replans=len([r for r in ctl.log[log0:] if r["event"] == "replan"]),
            applied=len([r for r in ctl.log[log0:] if r.get("applied")])))
        r = res["runs"][-1]
        print(f"[{a.policy} {a.budget_mb}MB] {r['segment']:<22} tok/s={r['tok_s']:.2f} (excl. planning {r['tok_s_excl_planning']:.2f}) "
              f"disk/tok={r['disk_bytes_per_token'] / 1e6:.0f}MB hit={100 * r['expert_hit_rate']:.1f}% iow={100 * r['io_wait_share']:.0f}% "
              f"ppl={r['ppl']:.3f} identical={same}/{a.steps} replans={r['replans']} applied={r['applied']} "
              f"limit={r['cgroup_limit_mb']:.0f}MB usage={r['cgroup_usage_mb']:.0f}MB"
              + (f" EVENT->{ev['new_budget_mb']}MB applied={ev['limit_applied']} {ev['error']}" if ev else ""), flush=True)
        json.dump(dict(res, log=ctl.log, summary=ctl.summary()), open(a.out, "w"), indent=1)
    m.close()


if __name__ == "__main__":
    main()
