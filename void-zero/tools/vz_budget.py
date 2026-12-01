#!/usr/bin/env python3
"""VOID ZERO — run OLMoE under a HARD RAM limit (cgroup v1) with a residency policy, and measure everything.

    python3 tools/vz_budget.py --vzm model.vzm --calib results/phase7b/calibration_olmoe_q4.json \
        --budget-mb 1024 --policy planner|baseline --out results/phase7b/budget_planner_1024.json

The process moves itself into a memory cgroup BEFORE importing numpy or the engine, so every byte it
allocates (interpreter, libraries, model, scratch, page cache) counts against the limit. It never
imports the tokenizer (token ids come from the .npy files written by vz_profile.py).
Measured per run: cgroup max usage, RSS, memory breakdown (globals / ring / dense cache / expert cache /
KV), disk bytes per decoded token, dense + expert cache hit rates, dense re-reads per layer, I/O wait,
decode tokens/s, prefill time, perplexity (1024 WikiText-2 tokens, 128-token windows) and correctness
(prompt logits bit-identical to the unlimited RAM-mode reference, 32 greedy tokens identical).
"""
import os
import sys

CG = "/sys/fs/cgroup/memory/vz_budget"


def enter_cgroup(limit_mb):
    os.makedirs(CG, exist_ok=True)
    v = str(limit_mb * 1024 * 1024)
    mem, memsw = os.path.join(CG, "memory.limit_in_bytes"), os.path.join(CG, "memory.memsw.limit_in_bytes")
    try:   # migrate pages the interpreter already owns, so they are charged to this cgroup too
        with open(os.path.join(CG, "memory.move_charge_at_immigrate"), "w") as fh:
            fh.write("3")
    except OSError:
        pass
    open(os.path.join(CG, "cgroup.procs"), "w").write(str(os.getpid()))
    for order in ((memsw, mem), (mem, memsw)):     # keep memory.limit <= memsw.limit during the change
        try:
            for f in order:
                if os.path.exists(f):
                    with open(f, "w") as fh:
                        fh.write(v)
            break
        except OSError:
            continue
    if int(open(mem).read()) != limit_mb * 1024 * 1024:
        raise SystemExit("could not set the cgroup memory limit")
    open(os.path.join(CG, "memory.max_usage_in_bytes"), "w").write("0")


def cg(name):
    return int(open(os.path.join(CG, name)).read())


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--vzm", required=True)
    ap.add_argument("--calib", required=True)
    ap.add_argument("--data", default="/home/user/models/data")
    ap.add_argument("--name", default="olmoe")
    ap.add_argument("--budget-mb", type=int, required=True)
    ap.add_argument("--policy", choices=["planner", "baseline"], default="planner")
    ap.add_argument("--no-ppl", action="store_true")
    ap.add_argument("--prefetch", type=int, default=0, help="0 off, 1 pre-gating, 2 table")
    ap.add_argument("--lookahead", type=int, default=1)
    ap.add_argument("--topn", type=int, default=8)
    ap.add_argument("--table", help=".npy [L][E][E] for --prefetch 2")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    enter_cgroup(a.budget_mb)                         # before any large import

    import json
    import time
    import numpy as np
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import vz_lib
    import vz_planner

    res = dict(budget_mb=a.budget_mb, policy=a.policy, file=os.path.basename(a.vzm),
               prefetch=dict(mode=a.prefetch, lookahead=a.lookahead, topn=a.topn, table=a.table))

    def save():
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)

    cal = json.load(open(a.calib))
    trace = np.load(a.calib.replace(".json", ".trace.npz"))["trace"]
    ref = np.load(a.calib.replace(".json", ".reference.npz"))
    prompt = np.load(os.path.join(a.data, f"{a.name}_prompt64.npy"))
    ppl_ids = np.load(os.path.join(a.data, f"{a.name}_ppl1024.npy"))
    used = cg("memory.usage_in_bytes")
    res["used_before_open_mb"] = used / 2**20

    CTX, R = 128, 3
    m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_STREAM, max_seq=CTX, io_threads=4, ring=R, lazy=True)
    L, E = m.h.n_layers, m.h.n_experts
    dense, exp_b = m.layer_bytes()
    st0 = m.stats()
    from vz_import import read_vzm
    _, ents = read_vzm(a.vzm)
    ent = {e["name"]: e for e in ents}

    def region(e):
        lo = e["offset"] // 4096 * 4096
        return (e["offset"] + e["nbytes"] + 4095) // 4096 * 4096 - lo
    sizes = dict(dense=dense, expert=exp_b, embd=region(ent["tok_embd"]),
                 head=region(ent["lm_head"]) + region(ent["out_norm"]), ring=R * max(dense),
                 kv=int(st0["kv_cache_bytes"]), scratch=48 << 20, n_experts=E)
    res["sizes"] = sizes
    if a.policy == "planner":
        p = vz_planner.plan(a.budget_mb << 20, used, dense, exp_b, sizes["embd"], sizes["head"], sizes["ring"],
                            sizes["kv"], sizes["scratch"], trace, cal["t_batch"], E)
    else:
        p = vz_planner.baseline_plan(a.budget_mb << 20, used, dense, exp_b, sizes["embd"], sizes["head"],
                                     sizes["ring"], sizes["kv"], sizes["scratch"], E)
    res["plan"] = p
    save()
    t0 = time.perf_counter()
    m.set_plan(p["dense_resident"], p["expert_slots"], p["embd_resident"])
    m.preload()
    if a.prefetch:
        m.set_prefetch(a.prefetch, a.lookahead, a.topn, 4, np.load(a.table) if a.table else None)
    res["preload_s"] = time.perf_counter() - t0
    res["verify_resident_bad_tensors"] = m.verify_resident()

    # ---- correctness + decode (prompt 64 tokens, 32 greedy tokens)
    m.reset_stats()
    t0 = time.perf_counter()
    lg = m.forward(prompt, 0)
    res["prefill_s"] = time.perf_counter() - t0
    res["prompt_logits_bit_identical"] = bool(np.array_equal(lg, ref["logits"]))
    res["prompt_logits_max_abs_diff"] = float(np.abs(lg - ref["logits"]).max())
    pre = m.stats()
    m.reset_stats()
    ls0 = m.layer_stats()
    pos, gen = len(prompt), []
    t0 = time.perf_counter()
    for _ in range(32):
        t = int(np.argmax(lg))
        gen.append(t)
        lg = m.forward([t], pos)
        pos += 1
    dt = time.perf_counter() - t0
    st = m.stats()
    ls1 = m.layer_stats()
    same = next((i for i, (x, y) in enumerate(zip(gen, ref["greedy"].tolist())) if x != y), 32)
    hits, miss = st["expert_hits"], st["expert_misses"]
    res["decode"] = dict(
        tokens=32, tok_s=32 / dt, s_per_token=dt / 32, greedy_identical=same,
        disk_bytes_per_token=st["bytes_read"] / 32, dense_bytes_per_token=st["dense_bytes_read"] / 32,
        expert_bytes_per_token=st["expert_bytes_read"] / 32, embd_bytes_per_token=st["embedding_bytes_read"] / 32,
        expert_hit_rate=hits / max(hits + miss, 1),
        dense_hit_rate=st["dense_hits"] / max(st["dense_hits"] + st["dense_misses"], 1),
        dense_rereads_per_layer=[b - a_ for a_, b in zip(ls0["dense_reads"], ls1["dense_reads"])],
        io_wait_s=st["io_wait_s"], io_wait_share=st["io_wait_s"] / dt, expert_load_s=st["expert_load_s"],
        compute_s=st["forward_s"] - st["io_wait_s"],
        prefetch_issued=st["prefetch_issued"], prefetch_bytes_per_token=st["prefetch_bytes"] / 32,
        prefetch_hits=st["prefetch_hits"], prefetch_hit_rate=st["prefetch_hits"] / max(st["prefetch_issued"], 1),
        prefetch_wasted_bytes_per_token=st["prefetch_wasted_bytes"] / 32, prefetch_wait_s=st["prefetch_wait_s"],
        sync_expert_load_s=st["expert_load_s"],
        prediction_recall=st["pred_hits"] / max(st["pred_true"], 1),
        prediction_precision=st["pred_hits"] / max(st["pred_n"], 1))
    res["prefill"] = dict(bytes=pre["bytes_read"], io_wait_s=pre["io_wait_s"])
    res["memory"] = dict(global_mb=st["mem_global_bytes"] / 2**20, ring_mb=st["mem_ring_bytes"] / 2**20,
                         dense_cache_mb=st["mem_dense_bytes"] / 2**20, expert_cache_mb=st["mem_expert_bytes"] / 2**20,
                         kv_cache_mb=st["kv_cache_bytes"] / 2**20)
    res["cgroup_max_usage_mb_decode"] = cg("memory.max_usage_in_bytes") / 2**20
    res["rss_peak_mb_decode"] = vz_lib.rss_mb()[1]
    save()

    # ---- perplexity under the same limit
    if not a.no_ppl:
        tot, n = 0.0, 0
        t0 = time.perf_counter()
        m.reset_stats()
        for s in range(0, len(ppl_ids) - CTX + 1, CTX):
            w = ppl_ids[s:s + CTX]
            out = m.forward(w, 0, all_logits=True)
            for i in range(CTX - 1):
                row = out[i].astype(np.float64)
                mx = row.max()
                tot += float(np.log(np.exp(row - mx).sum()) + mx - row[w[i + 1]])
                n += 1
            del out
        res["perplexity"] = dict(ppl=float(np.exp(tot / n)), predicted_tokens=n, ctx=CTX,
                                 seconds=time.perf_counter() - t0, disk_bytes=m.stats()["bytes_read"])
    res["cgroup_max_usage_mb"] = cg("memory.max_usage_in_bytes") / 2**20
    res["cgroup_failcnt"] = cg("memory.failcnt")
    res["rss_peak_mb"] = vz_lib.rss_mb()[1]
    res["verify_resident_bad_tensors_end"] = m.verify_resident()
    m.close()
    save()
    d = res["decode"]
    if a.prefetch:
        print(f"  prefetch mode={a.prefetch} look={a.lookahead} n={a.topn}: recall={d['prediction_recall']:.3f} "
              f"issued={d['prefetch_issued']:.0f} hit_rate={d['prefetch_hit_rate']:.3f} "
              f"pf_MB/tok={d['prefetch_bytes_per_token'] / 1e6:.1f} waste_MB/tok={d['prefetch_wasted_bytes_per_token'] / 1e6:.1f} "
              f"sync_load={d['sync_expert_load_s']:.2f}s pf_wait={d['prefetch_wait_s']:.2f}s")
    print(f"[{a.policy} {a.budget_mb}MB] dense_res={sum(p['dense_resident'])}/{L} slots={sum(p['expert_slots'])} "
          f"embd={p['embd_resident']} decode={d['tok_s']:.2f} tok/s disk/tok={d['disk_bytes_per_token'] / 1e6:.1f}MB "
          f"(dense {d['dense_bytes_per_token'] / 1e6:.1f}) exp_hit={100 * d['expert_hit_rate']:.1f}% "
          f"dense_hit={100 * d['dense_hit_rate']:.1f}% iowait={100 * d['io_wait_share']:.0f}% "
          f"ppl={res.get('perplexity', {}).get('ppl', float('nan')):.4f} ok={res['prompt_logits_bit_identical']}/"
          f"{d['greedy_identical']} cg_max={res['cgroup_max_usage_mb']:.0f}MB")


if __name__ == "__main__":
    main()
