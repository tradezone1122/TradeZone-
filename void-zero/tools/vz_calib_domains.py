#!/usr/bin/env python3
"""VOID ZERO — expert-selection traces per workload domain (phase 8 part D).

    python3 tools/vz_calib_domains.py --vzm olmoe-q4.vzm --base results/phase7b/calibration_olmoe_q4.json \
        --data <data> --out-dir results/phase8/step3

For each domain's CALIBRATION tokens (disjoint from its evaluation tokens): prefill 64 tokens, then 256
teacher-forced single-token steps (the domain's own text, not the model's continuation); the engine's
online trace records the top-k experts of every step. Writes calibration_<domain>.json (+ .trace.npz),
reusing the measured storage costs (t_batch) of the base calibration, and calibration_mixed.json built from
equal shares (64 steps) of every domain.
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--vzm", required=True); ap.add_argument("--base", required=True)
ap.add_argument("--data", required=True); ap.add_argument("--out-dir", required=True)
ap.add_argument("--domains", nargs="+", default=["en_wiki", "ar_wiki", "code", "chat"])
a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
base = json.load(open(a.base))
m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_STREAM, max_seq=330, io_threads=4, ring=3, lazy=True)
L, E = m.h.n_layers, m.h.n_experts
m.set_plan([1] * L, [E] * L, True)
traces = {}
for d in a.domains:
    ids = np.load(os.path.join(a.data, f"olmoe_{d}_calib.npy")).tolist()
    m.forward(ids[:64], 0)
    m.trace_enable(512)
    for i in range(256):
        m.forward([ids[64 + i]], 64 + i)
    tr = m.trace_read().astype(np.int16)
    traces[d] = tr
    out = os.path.join(a.out_dir, f"calibration_{d}.json")
    np.savez(out.replace(".json", ".trace.npz"), trace=tr)
    json.dump(dict(base, source=f"domain {d}: 256 teacher-forced steps", trace_tokens=len(tr)), open(out, "w"), indent=1)
    print(d, tr.shape)
mix = np.concatenate([traces[d][:64] for d in a.domains])
out = os.path.join(a.out_dir, "calibration_mixed.json")
np.savez(out.replace(".json", ".trace.npz"), trace=mix)
json.dump(dict(base, source="mixed: 64 steps of each of " + ",".join(a.domains), trace_tokens=len(mix)), open(out, "w"), indent=1)
# how different are the domains? total-variation distance of per-layer expert usage
def hist(t):
    h = np.stack([np.bincount(t[:, l, :].ravel().astype(int), minlength=E) for l in range(L)]).astype(float)
    return h / h.sum(1, keepdims=True)
H = {d: hist(t) for d, t in traces.items()}
H["wikitext_phase7b"] = hist(np.load(a.base.replace(".json", ".trace.npz"))["trace"])
names = list(H)
tv = {f"{x}|{y}": float(0.5 * np.abs(H[x] - H[y]).sum(1).mean()) for x in names for y in names if x < y}
json.dump(tv, open(os.path.join(a.out_dir, "domain_distance.json"), "w"), indent=1)
for k, v in sorted(tv.items(), key=lambda kv: kv[1]):
    print(f"TV {k}: {v:.3f}")
m.close()
