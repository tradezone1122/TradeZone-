#!/usr/bin/env python3
"""Phase 9 M5 benchmark: one MoE layer (layer 7) compiled from VOID LANG, decode (T=1) and prefill (T=32):
time per layer for CPU serial / CPU expert-parallel / NDP (EMULATED device), bytes over the host<->device
interface, and expert weight bytes the computation touches. Inputs are real residual-stream activations."""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

VZM = "/home/user/models/vzm/olmoe-1b-7b-q4.vzm"
out = sys.argv[1]
src = open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "lang", "olmoe.void")).read()
path = "/tmp/moe7_bench.vzx"
_, meta, _ = compile_source(src, path, entry="moe_layer_7")
m = vz_lib.Model(VZM, mode=vz_lib.MODE_RAM, max_seq=256)
ids = np.load("/home/user/models/data/olmoe_en_wiki_eval.npy")[:200].tolist()
inputs = {}
cap = {}
m.capture(cap)
m.forward(ids[:32], 0)
m.capture(None)
inputs[32] = (cap[("layer_out", 6)] + cap[("attn_out", 7)]).reshape(32, -1)
singles = []
for i in range(24):
    cap = {}
    m.capture(cap)
    m.forward([ids[32 + i]], 32 + i)
    m.capture(None)
    singles.append((cap[("layer_out", 6)] + cap[("attn_out", 7)]).reshape(1, -1))
dev = vz_lib.NDP(VZM, units=8, max_t=64)
rt = vz_lib.Runtime(path, m, max_t=64, max_seq=256)
xin = meta["inputs"]["x"]
res = dict(note="NDP = emulated device (separate process on the same 4 cores); not physical near-data hardware", runs=[])
for cfg, backend, par in (("cpu_serial", "cpu", False), ("cpu_parallel", "cpu", True), ("ndp_emulated", "ndp", True)):
    rt.set_backend(backend, dev if backend == "ndp" else None, par)
    for T in (1, 32):
        xs = singles if T == 1 else [inputs[32]] * 8
        rt.set_input(xin, xs[0]); rt.run(T=T)                       # warm-up
        rt.reset_stats()
        ts = []
        for x in xs:
            rt.set_input(xin, x)
            t0 = time.perf_counter()
            rt.run(T=T)
            ts.append(time.perf_counter() - t0)
        st = rt.stats()
        n = len(xs)
        res["runs"].append(dict(config=cfg, T=T, ms_per_layer_median=float(np.median(ts) * 1e3),
                                ms_per_layer_min=float(np.min(ts) * 1e3), experts_per_layer=st["dispatched_experts"] / n,
                                expert_weight_MB_touched_per_layer=st["dispatched_experts"] / n * 3.538944,
                                interface_KB_per_layer=(st["ndp_bytes_to"] + st["ndp_bytes_from"]) / n / 1e3,
                                op_ms={k: v / n * 1e3 for k, v in st["op_seconds"].items()}, fallbacks=st["ndp_fallbacks"]))
        r = res["runs"][-1]
        print(cfg, T, f"{r['ms_per_layer_median']:.2f} ms/layer, experts {r['experts_per_layer']:.1f}, "
                      f"weights {r['expert_weight_MB_touched_per_layer']:.1f} MB, interface {r['interface_KB_per_layer']:.1f} KB")
json.dump(res, open(out, "w"), indent=1)
rt.close(); dev.close(); m.close()
