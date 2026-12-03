#!/usr/bin/env python3
"""Run real VOID LANG programs (lang/olmoe.void, lang/olmo.void, lang/qwen2.void) through the VOID runtime with the
execution trace on, check the numerical outputs against the existing engine, and replay the traces on the simulator's
architecture presets. Prefill (64 tokens) and decode (16 steps) are simulated separately.

    python3 tools/void_sim/run_programs.py --out results/phase11/sim_programs.json

Every timing number written by this script for an architecture preset is SIMULATED. The only MEASURED numbers are the
CPU wall times of the same runs (field `measured_cpu_*`), used to check the model with the cpu4_calibration preset.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
import vz_lib  # noqa: E402
from sim import PRESETS, Sim, host_presets, summarize  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(HERE))
MD, DD = "/home/user/models/vzm/", "/home/user/models/data/"
PROGRAMS = {"olmoe": ("olmoe", "olmoe", "olmoe-1b-7b-q4.vzm", "olmoe_en_wiki_eval.npy"),
            "olmo": ("olmo", None, "olmo-1b-q4mix.vzm", "olmoe_en_wiki_eval.npy"),
            "qwen2": ("qwen2", None, "qwen2.5-0.5b-q4.vzm", "qwen_eval.npy")}


def run_program(name, prefill=64, decode=16):
    src, entry, vzm, data = PROGRAMS[name]
    out = f"/tmp/sim_{name}.vzx"
    compile_source(open(os.path.join(ROOT, "lang", src + ".void")).read(), out, entry=entry, model_override=MD + vzm)
    ids = np.load(DD + data).tolist()[:prefill + decode]
    ref_m = vz_lib.Model(MD + vzm, mode=vz_lib.MODE_RAM, max_seq=prefill + decode + 8)
    ref = [ref_m.forward(ids[:prefill], 0)] + [ref_m.forward([t], prefill + i) for i, t in enumerate(ids[prefill:])]
    ref_m.close()
    m = vz_lib.Model(MD + vzm, mode=vz_lib.MODE_RAM, max_seq=prefill + decode + 8)
    rt = vz_lib.Runtime(out, m, max_t=prefill, max_seq=prefill + decode + 8)
    rt.set_backend("cpu", None, True)
    rt.run(ids[:8], pos=0)                                             # warm-up (not traced)
    rt.trace_enable(400000)
    t0 = time.perf_counter()
    got = [rt.run(ids[:prefill], pos=0)[0]]
    t_pre = time.perf_counter() - t0
    tr_pre = rt.trace_read()
    rt.trace_enable(400000)
    t1 = time.perf_counter()
    got += [rt.run([t], pos=prefill + i)[0] for i, t in enumerate(ids[prefill:])]
    t_dec = time.perf_counter() - t1
    tr_dec = rt.trace_read()
    rt.trace_enable(0)
    rt.close()
    m.close()
    identical = all(np.array_equal(a, b) for a, b in zip(ref, got))
    return dict(identical=identical, tr_pre=tr_pre, tr_dec=tr_dec, measured_cpu_prefill_s=t_pre,
                measured_cpu_decode_ms_per_token=t_dec / decode * 1e3, prefill=prefill, decode=decode,
                trace_records=dict(prefill=len(tr_pre), decode=len(tr_dec)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--programs", nargs="+", default=list(PROGRAMS))
    ap.add_argument("--presets", nargs="+", default=list(PRESETS))
    ap.add_argument("--out", required=True)
    ap.add_argument("--curve", help="S2: kernel curve measured on this host (adds cpu4_curve_host, cpu4_expert_parallel)")
    ap.add_argument("--repeat", type=int, default=1, help="measure the CPU run this many times (all runs are kept)")
    a = ap.parse_args()
    if a.curve:
        PRESETS.update(host_presets(a.curve))
        if a.presets == list(PRESETS)[:4]:
            a.presets = list(PRESETS)
    res = dict(label="Timing fields per preset are SIMULATED. measured_cpu_* are MEASURED wall times of the same runs.",
               programs={})
    for p in a.programs:
        runs = [run_program(p) for _ in range(max(1, a.repeat))]
        r = runs[0]
        dec = sorted(x["measured_cpu_decode_ms_per_token"] for x in runs)
        entry = dict(correct_vs_engine=all(x["identical"] for x in runs), measured_cpu_prefill_s=r["measured_cpu_prefill_s"],
                     measured_cpu_decode_ms_per_token=r["measured_cpu_decode_ms_per_token"],
                     measured_cpu_decode_ms_per_token_all_runs=dec,
                     measured_cpu_decode_ms_per_token_median=dec[len(dec) // 2],
                     trace_records=r["trace_records"], simulated={})
        for name in a.presets:
            arch = PRESETS[name]
            sp = Sim(arch).run(r["tr_pre"])
            sd = Sim(arch).run(r["tr_dec"])
            entry["simulated"][name] = dict(prefill=summarize(arch, sp, r["prefill"]), decode=summarize(arch, sd, r["decode"]))
            d = entry["simulated"][name]["decode"]
            print(f"{p:6s} {name:17s} correct={r['identical']}  SIMULATED decode {d['simulated_ms_per_token']:8.3f} ms/token  "
                  f"MAC util {d['mac_utilization']:.3f}  bank util {d['bank_bw_utilization']:.3f}  "
                  f"needs {d['required_weight_GBps']:.0f} GB/s  (measured CPU {r['measured_cpu_decode_ms_per_token']:.1f} ms)",
                  file=sys.stderr)
        res["programs"][p] = entry
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
