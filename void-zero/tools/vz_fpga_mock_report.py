#!/usr/bin/env python3
"""H1.6 report: run VZX programs on the VZ_BK_FPGA backend with the MOCK device (a software model of
rtl/vz_axi_tile.sv — NOT hardware) and record what the backend did: rows offloaded / fallen back / not offloadable,
bytes the host would send to the device, device cycles predicted by the HDL-simulation formula, and the agreement
with the CPU reference (greedy tokens, logits). Nothing here is a hardware measurement.

    python3 tools/vz_fpga_mock_report.py --out results/h1/fpga_mock_report.json
"""
import argparse
import json
import os
import sys
import tempfile

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_lib  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

MODELS = [("qwen2.5-0.5b-q4", "qwen2.void", None, "/home/user/models/vzm/qwen2.5-0.5b-q4.vzm", "/home/user/models/data/qwen_eval.npy"),
          ("olmo-1b-q4mix", "olmo.void", None, "/home/user/models/vzm/olmo-1b-q4mix.vzm", "/home/user/models/data/olmoe_en_wiki_eval.npy"),
          ("olmoe-1b-7b-q4", "olmoe.void", "olmoe", "/home/user/models/vzm/olmoe-1b-7b-q4.vzm", "/home/user/models/data/olmoe_en_wiki_eval.npy")]


def run(q, m, ids, n_new, spec):
    rt = vz_lib.Runtime(q, m, max_t=16, max_seq=64)
    dev = vz_lib.FpgaDevice(spec) if spec else None
    try:
        if dev:
            rt.set_backend("fpga", fdev=dev)
        lg = [rt.run(ids, pos=0)[-1].copy()]
        toks, pos = [], len(ids)
        for _ in range(n_new):
            toks.append(int(np.argmax(lg[-1])))
            lg.append(rt.run([toks[-1]], pos=pos)[-1].copy())
            pos += 1
        return toks, lg, rt.fpga_stats(), dev.stats() if dev else None, dev.caps() if dev else None
    finally:
        rt.close()
        if dev:
            dev.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", type=int, default=8)
    ap.add_argument("--new", type=int, default=4)
    ap.add_argument("--out")
    a = ap.parse_args()
    out = dict(label="MOCK DEVICE (software model of the tile), NOT hardware; device cycles = HDL-simulation formula",
               prompt_tokens=a.prompt, new_tokens=a.new, models={})
    tmp = tempfile.mkdtemp(prefix="vzfm_")
    for name, src, entry, vzm, data in MODELS:
        if not os.path.exists(vzm):
            out["models"][name] = "SKIPPED: model file not present"
            continue
        q = os.path.join(tmp, name + ".vzx")
        kw = dict(entry=entry) if entry else {}
        compile_source(open(os.path.join(ROOT, "lang", src)).read(), q, model_override=vzm, **kw)
        ids = np.load(data)[:a.prompt].tolist()
        m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=64)
        try:
            ct, cl, _, _, _ = run(q, m, ids, a.new, None)
            ft, fl, (rows, fb, cpu_rows), ds, caps = run(q, m, ids, a.new, "mock")
        finally:
            m.close()
        rel = [float(np.linalg.norm(x - y) / np.linalg.norm(y)) for x, y in zip(fl, cl)]
        steps = 1 + a.new
        out["models"][name] = dict(
            device=caps["name"], greedy_tokens_identical=ft == ct, tokens_fpga=ft, tokens_cpu=ct,
            logits_rel_l2_vs_cpu=rel, rows_offloaded=rows, rows_fallback_after_device_error=fb,
            rows_not_offloadable=cpu_rows, device_load_bytes=ds["load_bytes"],
            device_load_bytes_per_step=ds["load_bytes"] / steps, device_cycles=ds["device_cycles"],
            device_cycles_per_decode_step_estimate=ds["device_cycles"] / steps, tile_errors=ds["tile_errors"],
            note="weights are re-sent for every VQMV (no resident weights yet): load bytes are the host-link traffic "
                 "this backend would need; resident weights (roadmap step 4) remove it")
        print(name, json.dumps(out["models"][name])[:400])
    if a.out:
        os.makedirs(os.path.dirname(a.out), exist_ok=True)
        json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
