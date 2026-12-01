#!/usr/bin/env python3
"""FP32 check for the VOID MEMORY ENGINE: OLMoE FP32 (27.7 GB file) run with residency plans must give
bit-identical logits to the phase-7 configuration (all dense streamed, uniform expert cache), which was
validated layer by layer against PyTorch (results/phase7/validation_olmoe_f32.json: logits rel 9.5e-7).
Also compares against the reference greedy tokens of that validation run.

    python3 tools/vz_fp32_residency_check.py --vzm olmoe-f32.vzm --hf <olmoe_dir> --out results/phase7b/fp32_residency_check.json
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--vzm", required=True); ap.add_argument("--hf", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
tok = vz_lib.load_tokenizer(a.hf)
prompts = ["The capital of France is", "In 1969, the first humans to walk on the Moon were"]
val = json.load(open(os.path.join(os.path.dirname(a.out), "..", "phase7", "validation_olmoe_f32.json")))
vref = {p["prompt"]: p for p in val["files"]["olmoe-1b-7b-f32.vzm"]["prompts"]}
configs = {
    "phase7: all dense streamed, 64 uniform slots": dict(dense=0, slots=4, embd=1),
    "phase7b: all dense resident, 8 slots/layer, embedding on disk": dict(dense=1, slots=8, embd=0),
    "phase7b: half dense resident, mixed slots": dict(dense="half", slots="mixed", embd=0),
}
res = {"configs": {}}
base = None
for name, c in configs.items():
    m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_STREAM, max_seq=96, io_threads=4, ring=3, lazy=True)
    L = m.h.n_layers
    dense = [1] * L if c["dense"] == 1 else [0] * L if c["dense"] == 0 else [l % 2 for l in range(L)]
    slots = [c["slots"]] * L if c["slots"] != "mixed" else [1 + (l * 5) % 9 for l in range(L)]
    m.set_plan(dense, slots, c["embd"])
    outs, gens = [], []
    t0 = time.perf_counter()
    for p in prompts:
        ids = tok.encode(p).ids
        lg = m.forward(ids, 0, all_logits=True)
        outs.append(lg)
        g, pos, last = [], len(ids), lg[-1]
        for _ in range(12):
            t = int(np.argmax(last)); g.append(t)
            last = m.forward([t], pos); pos += 1
        gens.append(tok.decode(g))
    st = m.stats(); ls = m.layer_stats()
    m.close()
    if base is None:
        base = outs
    same = all(np.array_equal(x, y) for x, y in zip(outs, base))
    res["configs"][name] = dict(bit_identical_to_phase7_config=bool(same), greedy=gens,
                                greedy_matches_validated_run=[vref[p]["gen_vz"].startswith(g) for p, g in zip(prompts, gens)],
                                seconds=time.perf_counter() - t0, disk_bytes=st["bytes_read"],
                                dense_reads_per_layer=ls["dense_reads"], mem_dense_mb=st["mem_dense_bytes"] / 2**20)
    print(f"{name}: bit_identical={same} greedy_ok={res['configs'][name]['greedy_matches_validated_run']} "
          f"dense_reads={ls['dense_reads'][:4]}... disk={st['bytes_read'] / 1e9:.1f}GB")
json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
