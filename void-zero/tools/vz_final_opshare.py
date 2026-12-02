#!/usr/bin/env python3
"""Final audit: which VOID instructions take the decode time and the weight bytes (MEASURED on this CPU, VOID runtime,
CPU reference backend). Used to state how much of a model the RTL matrix path covers.

    python3 tools/vz_final_opshare.py --out results/final/op_share.json
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "voidc"))
import vz_lib  # noqa: E402

MODELS = [("qwen2.5-0.5b-q4", "lang/qwen2.void", None), ("olmo-1b-q4mix", "lang/olmo.void", None),
          ("olmoe-1b-7b-q4", "lang/olmoe.void", "olmoe")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", type=int, default=16)
    a = ap.parse_args()
    root = os.path.dirname(HERE)
    res = dict(label="MEASURED on this CPU (VOID runtime, CPU reference backend) — not VOID hardware", models={})
    import subprocess
    import tempfile
    for name, src, entry in MODELS:
        vzm = f"/home/user/models/vzm/{name}.vzm"
        if not os.path.exists(vzm):
            continue
        out = os.path.join(tempfile.mkdtemp(), name + ".vzx")
        cmd = [sys.executable, os.path.join(HERE, "voidc", "voidc.py"), os.path.join(root, src), "-o", out, "--model", vzm]
        if entry:
            cmd += ["--entry", entry]
        subprocess.run(cmd, check=True, capture_output=True)
        m = vz_lib.Model(vzm, max_seq=256)
        rt = vz_lib.Runtime(out, m, max_t=64, max_seq=256)
        prompt = list(np.random.default_rng(0).integers(100, 20000, 32))
        rt.run(prompt, pos=0)                                     # prefill (not counted)
        tok, pos = 1000, len(prompt)
        rt.reset_stats()
        rt.trace_enable(400000)
        for _ in range(a.steps):
            lg = rt.run([tok], pos=pos)
            tok, pos = int(np.argmax(lg[-1])), pos + 1
        st = rt.stats()
        tr = rt.trace_read()
        ops = rt.OPS
        wb = {ops[o]: int(tr["w_bytes"][tr["op"] == o].sum()) for o in np.unique(tr["op"])}
        flops = {}
        for o in np.unique(tr["op"]):
            sel = tr[tr["op"] == o]
            if ops[o] == "QMV":
                flops["QMV"] = int((2 * sel["rows"].astype(np.int64) * sel["w_M"] * sel["w_K"]).sum())
        tot_w = sum(wb.values())
        op_s = st["op_seconds"]
        leaf = {k: v for k, v in op_s.items() if k != "DSP"}    # DSP time contains its region's instructions
        res["models"][name] = dict(
            decode_steps=a.steps, run_s=st["run_s"], op_seconds=op_s,
            qmv_time_share_of_leaf_ops=leaf.get("QMV", 0) / max(sum(leaf.values()), 1e-12),
            weight_bytes_by_op=wb, qmv_weight_byte_share=wb.get("QMV", 0) / max(tot_w, 1),
            qmv_flops=flops.get("QMV", 0), instructions_executed=int(len(tr)))
        print(name, {k: round(v, 3) for k, v in op_s.items()}, "QMV share", round(res["models"][name]["qmv_time_share_of_leaf_ops"], 3),
              "QMV bytes share", round(res["models"][name]["qmv_weight_byte_share"], 4), flush=True)
        rt.close()
        m.close()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
