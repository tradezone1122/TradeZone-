#!/usr/bin/env python3
"""VOID ZERO phase 10 benchmark: existing engine (vz_llm) vs the same model in VOID LANG on the VOID runtime.

    python3 tools/vz_phase10_bench.py --program olmo --vzm olmo-1b-q4mix.vzm --tokens olmoe_en_wiki_eval.npy \
        --configs engine void --rounds 3 --out results/phase10/10A/olmo_q4mix.json [--mode ram|stream] [--slots N]

One process per (configuration, round), configurations interleaved. Measures TTFT / prefill tok/s on a 64-token
prompt, decode tok/s on 48 greedy steps, peak RSS, bytes read from storage (engine counters), and checks that
VOID's greedy tokens equal the engine's. Stream mode: dense layers resident if they fit the plan given by
--dense-resident (default all), else streamed; expert slots --slots per layer (MoE).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
MD, DD = "/home/user/models/vzm/", "/home/user/models/data/"


def hwm_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024


def one(a):
    import vz_lib
    vzm = MD + a.vzm
    ids = np.load(DD + a.tokens).tolist()
    prompt = ids[:64]
    if a.mode == "ram":
        m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=192)
    else:
        m = vz_lib.Model(vzm, mode=vz_lib.MODE_STREAM, max_seq=192, lazy=True)
        L = m.h.n_layers
        dense = [1] * L if a.dense_resident < 0 else [1 if i < a.dense_resident else 0 for i in range(L)]
        m.set_plan(dense, [a.slots] * L if m.h.n_experts else None, True)
        m.preload()
        if a.prefetch:
            m.set_prefetch(1, lookahead=1, topn=8)
    rt = None
    if a.config == "void":
        rt = vz_lib.Runtime(a.vzx, m, max_t=64, max_seq=192)
        rt.set_backend("cpu", None, True)

        def fwd(t, pos):
            return rt.run(t, pos=pos)[0]
    else:
        m.set_expert_parallel(True)

        def fwd(t, pos):
            return m.forward(t, pos)
    fwd(prompt[:4], 0)
    m.reset_stats()
    t0 = time.perf_counter()
    lg = fwd(prompt, 0)
    ttft = time.perf_counter() - t0
    gen, t1 = [], time.perf_counter()
    for i in range(48):
        t = int(np.argmax(lg))
        gen.append(t)
        lg = fwd([t], 64 + i)
    dec = time.perf_counter() - t1
    st = m.stats()
    ex = st["expert_hits"] + st["expert_misses"]
    pf = dict(prefetch=a.prefetch, expert_hit_rate=st["expert_hits"] / ex if ex else None,
              expert_bytes_per_token=st["expert_bytes_read"] / 112,
              prefetch_bytes_per_token=st.get("prefetch_bytes", 0) / 112,
              prefetch_wasted_bytes_per_token=st.get("prefetch_wasted_bytes", 0) / 112,
              prefetch_wait_s=st.get("prefetch_wait_s", 0), io_wait_s=st["io_wait_s"],
              prediction_recall=st["pred_hits"] / st["pred_true"] if st.get("pred_true") else None,
              prediction_precision=st["pred_hits"] / st["pred_n"] if st.get("pred_n") else None)
    res = dict(config=a.config, mode=a.mode, ttft_s=ttft, prefill_tok_s=64 / ttft, decode_tok_s=48 / dec, greedy=gen,
               peak_rss_mb=hwm_mb(), storage_bytes_per_token=st["bytes_read"] / 112, **pf)
    if rt:
        s = rt.stats()
        res["decode_prefill_ms_by_op"] = {k: v * 1e3 for k, v in s["op_seconds"].items()}
        res["runtime_mb"] = (s["register_bytes"] + s["kv_bytes"]) / 2**20
        rt.close()
    m.close()
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--program")
    ap.add_argument("--vzm", required=True)
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--configs", nargs="+", default=["engine", "void"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--mode", default="ram", choices=["ram", "stream"])
    ap.add_argument("--slots", type=int, default=64)
    ap.add_argument("--dense-resident", type=int, default=-1)
    ap.add_argument("--entry")
    ap.add_argument("--prefetch", type=int, default=0, help="1: engine pre-gating prefetch on (stream mode)")
    ap.add_argument("--config")
    ap.add_argument("--vzx")
    ap.add_argument("--out")
    ap.add_argument("--warmup", type=int, default=0, help="unrecorded warm-up rounds before the measured rounds")
    a = ap.parse_args()
    if a.config:
        print(json.dumps(one(a)))
        return
    vzx_path = os.path.join(ROOT, "build", "void", f"{a.program}_{a.vzm}.vzx")
    from voidc.voidc import compile_source
    os.makedirs(os.path.dirname(vzx_path), exist_ok=True)
    compile_source(open(os.path.join(ROOT, "lang", a.program + ".void")).read(), vzx_path, entry=a.entry, model_override=MD + a.vzm)
    runs = []
    for r in range(-a.warmup, a.rounds):
        for c in a.configs:
            cmd = [sys.executable, __file__, "--config", c, "--vzm", a.vzm, "--tokens", a.tokens, "--vzx", vzx_path,
                   "--mode", a.mode, "--slots", str(a.slots), "--dense-resident", str(a.dense_resident), "--prefetch", str(a.prefetch)]
            p = subprocess.run(cmd, capture_output=True, text=True)
            if p.returncode:
                runs.append(dict(config=c, round=r, error=p.stderr[-1500:]))
                print(p.stderr[-800:], file=sys.stderr)
                continue
            x = json.loads(p.stdout.strip().splitlines()[-1])
            x["round"] = r
            if r < 0:
                continue                                          # warm-up round: not recorded
            runs.append(x)
            print(f"[{r}] {a.vzm} {a.mode} {c:6s} prefill {x['prefill_tok_s']:6.1f}  decode {x['decode_tok_s']:6.2f} tok/s  "
                  f"rss {x['peak_rss_mb']:.0f} MB  read {x['storage_bytes_per_token'] / 1e6:.1f} MB/tok", file=sys.stderr)
    json.dump(runs, open(a.out + ".raw.json", "w"), indent=1)
    ref = next((x["greedy"] for x in runs if x.get("config") == "engine" and "greedy" in x), None)
    for x in runs:
        if "greedy" in x:
            x["greedy_identical_to_engine"] = ref is not None and x["greedy"] == ref
            del x["greedy"]
    import vz_repro
    summary = {}
    for c in a.configs:
        xs = [x for x in runs if x.get("config") == c and "decode_tok_s" in x]
        summary[c] = {k: vz_repro.stats([x[k] for x in xs]) for k in ("prefill_tok_s", "decode_tok_s", "ttft_s", "peak_rss_mb")}
    if {"engine", "void"} <= set(summary):
        ev = lambda c, k: [x[k] for x in runs if x.get("config") == c and k in x]
        summary["void_vs_engine"] = {k: vz_repro.compare(ev("engine", k), ev("void", k)) for k in ("prefill_tok_s", "decode_tok_s")}
    man = vz_repro.manifest(models=[MD + a.vzm], datasets=[DD + a.tokens],
                            extra=dict(rounds=a.rounds, warmup=a.warmup, configs=a.configs, prompt_tokens=64, decode_steps=48,
                                       mode=a.mode, threads="all (4)", process_per_run=True))
    json.dump(dict(program=a.program, entry=a.entry, vzm=a.vzm, mode=a.mode, slots=a.slots, prefetch=a.prefetch,
                   manifest=man, summary=summary, runs=runs), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
