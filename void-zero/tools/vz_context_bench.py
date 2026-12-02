#!/usr/bin/env python3
"""VOID ZERO — context length vs RAM budget (phase 8 part B / F), under a real cgroup limit.

    python3 tools/vz_context_bench.py --vzm m.vzm --calib calib.json --budget-mb 1024 --context 2048 \
        --mode budget_engine|phase7b [--kv f32|q8] --out run.json

Workload: the first `context` tokens of a long WikiText-2 passage are prefilled, then 16 tokens are decoded
greedily. mode=phase7b reproduces the phase-7B behaviour (planner sized for a 128-position KV, no engine
memory limit, KV array sized to the context) -> shows what happens when the context grows unplanned.
mode=budget_engine uses tools/vz_budget_engine.py (KV reservation grows on demand, refusal with a reason if
the context cannot fit). Records: outcome (ok / refused + reason / killed), cgroup peak, prefill and decode
speed, KV bytes, expert slots before/after, and the last-token logits fingerprint (for equality checks).
"""
import argparse, hashlib, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vzm", required=True); ap.add_argument("--calib", required=True)
    ap.add_argument("--budget-mb", type=int, required=True); ap.add_argument("--context", type=int, required=True)
    ap.add_argument("--mode", choices=["budget_engine", "phase7b"], required=True)
    ap.add_argument("--tokens", default="/home/user/models/data/olmoe_long_eval.npy")
    ap.add_argument("--gen", type=int, default=16); ap.add_argument("--out", required=True)
    ap.add_argument("--kv", choices=["f32", "q8"], default="f32")
    a = ap.parse_args()
    import vz_budget
    vz_budget.CG = "/sys/fs/cgroup/memory/vz_ctx"
    vz_budget.enter_cgroup(a.budget_mb)
    import numpy as np
    import vz_budget_engine as BE, vz_lib, vz_planner
    from vz_planner import sizes_from_vzm
    res = dict(mode=a.mode, budget_mb=a.budget_mb, context=a.context, kv=a.kv, outcome="running")
    save = lambda: json.dump(res, open(a.out, "w"), indent=1)
    save()                                         # if the kernel kills us, the file says "running"
    cal = json.load(open(a.calib)); trace = np.load(a.calib.replace(".json", ".trace.npz"))["trace"]
    ids = np.load(a.tokens)[:a.context].tolist()
    used = vz_budget.cg("memory.usage_in_bytes")
    t0 = time.perf_counter()
    try:
        if a.mode == "budget_engine":
            eng = BE.BudgetEngine(a.vzm, a.budget_mb << 20, trace, cal["t_batch"], used, max_seq=4096,
                                  kv_type=1 if a.kv == "q8" else 0)
            res["max_context"] = eng.max_ctx
            res["engine_log"] = eng.log
            fwd, m = eng.forward, eng.m
        else:
            m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_STREAM, max_seq=a.context + a.gen + 1, io_threads=4, ring=3, lazy=True)
            sz = sizes_from_vzm(a.vzm, ctx=128)
            p = vz_planner.plan(a.budget_mb << 20, used, sz["dense"], sz["expert"], sz["embd"], sz["head"], sz["ring"],
                                sz["kv"], sz["scratch"], trace, cal["t_batch"], sz["n_experts"])
            m.set_plan(p["dense_resident"], p["expert_slots"], p["embd_resident"]); m.preload()
            def fwd(toks, pos):
                out = None
                for c in range(0, len(toks), 64):
                    out = m.forward(toks[c:c + 64], pos + c)
                return out
        t1 = time.perf_counter()
        lg = fwd(ids, 0)
        res["prefill_s"] = time.perf_counter() - t1
        res["prefill_tok_s"] = len(ids) / res["prefill_s"]
        res["prompt_fingerprint"] = hashlib.blake2b(lg.tobytes(), digest_size=12).hexdigest()
        pos, t2, gen = len(ids), time.perf_counter(), []
        for _ in range(a.gen):
            t = int(np.argmax(lg)); gen.append(t)
            lg = fwd([t], pos); pos += 1
        res["decode_tok_s"] = a.gen / (time.perf_counter() - t2)
        res["greedy"] = gen
        res["outcome"] = "ok"
        st = m.stats()
        res["kv_bytes_used"] = pos * 2 * m.h.n_layers * m.h.n_kv * m.h.head_dim * 4
        res["expert_slots_end"] = int(sum(m.monitor()["layers"]["expert_slots"]))
        res["refusals"], res["recoveries"] = st["refusals"], st["recoveries"]
        if a.mode == "budget_engine":
            res["engine_log"] = eng.log
    except BE.Refused as e:
        res["outcome"], res["reason"] = "refused", str(e)
    except RuntimeError as e:
        res["outcome"], res["reason"] = "error", str(e)
    res["seconds"] = time.perf_counter() - t0
    res["cgroup_max_mb"] = vz_budget.cg("memory.max_usage_in_bytes") / 2**20
    res["cgroup_failcnt"] = vz_budget.cg("memory.failcnt")
    save()
    print(f"[{a.mode} {a.budget_mb}MB ctx={a.context}] {res['outcome']} "
          f"{res.get('reason', '')[:90]} prefill={res.get('prefill_tok_s', 0):.1f} t/s decode={res.get('decode_tok_s', 0):.2f} t/s "
          f"cg_max={res['cgroup_max_mb']:.0f}MB slots_end={res.get('expert_slots_end')}")


if __name__ == "__main__":
    main()
