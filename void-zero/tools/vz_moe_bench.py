#!/usr/bin/env python3
"""VOID ZERO — MoE streaming benchmark: bytes actually read per token, expert-cache behaviour, speed.

    python3 tools/vz_moe_bench.py --hf <olmoe_dir> --vzm model.vzm --slots 16 64 256 1024 \
        [--prompt-len 64] [--gen 32] [--cgroup-limit-mb 1536] --out results/phase7/moe_bench.json

For every expert-cache size it opens the model in stream mode, prefills a WikiText-2 prompt, decodes
--gen tokens greedily and reports (engine counters, not estimates):
  * bytes read from storage per decoded token (dense parts + experts that missed the cache)
  * expert bytes TOUCHED per decoded token (what the router actually selected) and the same as a
    fraction of all expert bytes / of the whole file
  * expert-cache hit rate, decode tok/s, I/O wait share, process RSS peak.
With --cgroup-limit-mb the process places itself in a cgroup-v1 memory cgroup with that hard limit
(page cache included), so the run proves the model executes within that RAM budget.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_eval  # noqa: E402
import vz_import  # noqa: E402
import vz_lib  # noqa: E402

CG = "/sys/fs/cgroup/memory/vz_bench"


def enter_cgroup(limit_mb):
    os.makedirs(CG, exist_ok=True)
    v = str(limit_mb * 1024 * 1024)
    mem, memsw = os.path.join(CG, "memory.limit_in_bytes"), os.path.join(CG, "memory.memsw.limit_in_bytes")
    # cgroup v1 requires memory.limit <= memory.memsw.limit at all times: order the writes accordingly
    for order in ((memsw, mem), (mem, memsw)):
        try:
            for f in order:
                if os.path.exists(f):
                    open(f, "w").write(v)
            break
        except OSError:
            continue
    if int(open(mem).read()) != limit_mb * 1024 * 1024:
        raise SystemExit("could not set the cgroup memory limit")
    open(os.path.join(CG, "cgroup.procs"), "w").write(str(os.getpid()))
    open(os.path.join(CG, "memory.max_usage_in_bytes"), "w").write("0")


def cg_read(name):
    try:
        return int(open(os.path.join(CG, name)).read())
    except OSError:
        return None


def file_composition(path):
    meta, ents = vz_import.read_vzm(path)
    tot = sum(e["nbytes"] for e in ents)
    exp = sum(e["nbytes"] for e in ents if ".exp." in e["name"])
    glob = sum(e["nbytes"] for e in ents if e["layer"] < 0)
    return dict(tensor_bytes=tot, expert_bytes=exp, global_bytes=glob, dense_layer_bytes=tot - exp - glob)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--vzm", required=True)
    ap.add_argument("--slots", type=int, nargs="+", default=[16, 64, 256, 1024])
    ap.add_argument("--prompt-len", type=int, default=64)
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--cgroup-limit-mb", type=int)
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.cgroup_limit_mb:
        enter_cgroup(a.cgroup_limit_mb)
    tok = vz_lib.load_tokenizer(a.hf)
    ids = vz_eval.wikitext_ids(tok, a.prompt_len, vz_eval.WIKI)
    comp = file_composition(a.vzm)
    res = dict(file=os.path.basename(a.vzm), file_bytes=os.path.getsize(a.vzm), composition=comp,
               prompt_tokens=len(ids), gen=a.gen, cgroup_limit_mb=a.cgroup_limit_mb, runs=[])
    for slots in a.slots:
        m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_STREAM, max_seq=len(ids) + a.gen + 4, io_threads=4, ring=3)
        m.set_expert_cache(slots)
        resident = m.stats()["resident_weight_bytes"]
        t0 = time.perf_counter()
        logits = m.forward(ids, 0)
        ttft = time.perf_counter() - t0
        pre = m.stats()
        m.reset_stats()
        pos, nxt, out = len(ids), int(np.argmax(logits)), []
        t1 = time.perf_counter()
        for _ in range(a.gen):
            out.append(nxt)
            logits = m.forward([nxt], pos)
            nxt, pos = int(np.argmax(logits)), pos + 1
        dt = time.perf_counter() - t1
        st = m.stats()
        m.close()
        hits, miss = st["expert_hits"], st["expert_misses"]
        r = dict(expert_cache_slots=slots, resident_weight_bytes=resident, ttft_s=ttft,
                 prefill_bytes_read=pre["bytes_read"], prefill_expert_touched_bytes=pre["expert_touched_bytes"],
                 decode_tok_s=a.gen / dt, decode_s_per_token=dt / a.gen,
                 bytes_read_per_token=st["bytes_read"] / a.gen,
                 expert_bytes_read_per_token=st["expert_bytes_read"] / a.gen,
                 expert_touched_per_token=st["expert_touched_bytes"] / a.gen,
                 expert_touched_fraction_of_experts=st["expert_touched_bytes"] / a.gen / comp["expert_bytes"],
                 read_fraction_of_file=st["bytes_read"] / a.gen / res["file_bytes"],
                 expert_hit_rate=hits / max(hits + miss, 1), io_wait_share=st["io_wait_s"] / dt,
                 storage_GBps=st["bytes_read"] / dt / 1e9, rss_peak_mb=vz_lib.rss_mb()[1],
                 cgroup_max_usage_mb=(cg_read("memory.max_usage_in_bytes") or 0) / 2 ** 20 if a.cgroup_limit_mb else None,
                 text=tok.decode(out))
        res["runs"].append(r)
        print(f"slots={slots:5d} resident={resident / 1e6:7.0f}MB decode={r['decode_tok_s']:.3f} tok/s "
              f"read/tok={r['bytes_read_per_token'] / 1e6:8.1f}MB ({100 * r['read_fraction_of_file']:.1f}% of file) "
              f"experts touched/tok={r['expert_touched_per_token'] / 1e6:.1f}MB "
              f"({100 * r['expert_touched_fraction_of_experts']:.2f}% of expert bytes) hit={100 * r['expert_hit_rate']:.1f}% "
              f"io_wait={100 * r['io_wait_share']:.0f}% rss_peak={r['rss_peak_mb']:.0f}MB"
              + (f" cgroup_peak={r['cgroup_max_usage_mb']:.0f}MB" if a.cgroup_limit_mb else ""), flush=True)
        if a.out:  # written after every run, so runs completed before a kill (e.g. cgroup OOM) are kept
            os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
            json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
