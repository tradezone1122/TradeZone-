#!/usr/bin/env python3
"""Phase 16: numerical effect of the optional AMX path (VZ_AMX=1) on whole models (MEASURED, this CPU).
For each model: perplexity (8 windows x 128 tokens, all-logits => T=128 so every quantised matmul with T>=16 uses AMX),
logits difference vs the reference kernel, top-1 agreement, and 32 greedy tokens after a 128-token prompt.
Each mode runs in its own process (the AMX choice is made once per process).
    python3 tools/vz_phase16_amx_quality.py --out results/phase16/amx_quality.json"""
import argparse, json, os, subprocess, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = {"olmoe": ("/home/user/models/vzm/olmoe-1b-7b-q4.vzm", "olmoe_ppl1024.npy", "olmoe_en_wiki_eval.npy"),
          "olmo": ("/home/user/models/vzm/olmo-1b-q4mix.vzm", "olmoe_ppl1024.npy", "olmoe_en_wiki_eval.npy"),
          "qwen": ("/home/user/models/vzm/qwen2.5-0.5b-q4.vzm", "qwen_ppl1024.npy", "qwen_eval.npy")}
CHILD = r'''
import sys, json, numpy as np
sys.path.insert(0, sys.argv[1]); import vz_lib
vzm, pplf, promptf, out = sys.argv[2:6]
m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=256)
ids = np.load("/home/user/models/data/" + pplf).tolist()
nll, n, keep = 0.0, 0, []
for s in range(0, 1024, 128):
    w = ids[s:s + 129][:128]
    lg = m.forward(w, 0, all_logits=True).astype(np.float64)
    mx = lg[:-1].max(1, keepdims=True)
    nll += float((np.log(np.exp(lg[:-1] - mx).sum(1)) + mx[:, 0] - lg[np.arange(127), w[1:]]).sum()); n += 127
    keep.append(lg[::8].astype(np.float32))
p = np.load("/home/user/models/data/" + promptf)[:128].tolist()
lg = m.forward(p, 0); gen = []
for i in range(32):
    t = int(np.argmax(lg)); gen.append(t); lg = m.forward([t], 128 + i)
np.save(out, np.concatenate(keep))
print(json.dumps(dict(ppl=float(np.exp(nll / n)), greedy=gen, amx=vz_lib.lib().vz_amx_active())))
'''


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    res = dict(note="MEASURED on this CPU; AMX mode is deterministic but not bit-identical to the reference kernel", models={})
    for name, (vzm, pplf, pf) in MODELS.items():
        r = {}
        for amx in (0, 1):
            npy = f"/tmp/amxq_{name}_{amx}.npy"
            p = subprocess.run([sys.executable, "-c", CHILD, HERE, vzm, pplf, pf, npy], capture_output=True, text=True,
                               env=dict(os.environ, VZ_AMX=str(amx)))
            r[amx] = json.loads(p.stdout.strip().splitlines()[-1]); r[amx]["logits"] = np.load(npy)
        a0, a1 = r[0]["logits"], r[1]["logits"]
        rel = np.linalg.norm(a1 - a0, axis=1) / np.linalg.norm(a0, axis=1)
        res["models"][name] = dict(amx_active=r[1]["amx"], ppl_reference=r[0]["ppl"], ppl_amx=r[1]["ppl"],
                                   ppl_rel_change=r[1]["ppl"] / r[0]["ppl"] - 1, logits_rel_l2_mean=float(rel.mean()),
                                   logits_rel_l2_max=float(rel.max()), max_abs_diff=float(np.abs(a1 - a0).max()),
                                   top1_agreement=float((a1.argmax(1) == a0.argmax(1)).mean()),
                                   greedy_identical_tokens=int(sum(x == y for x, y in zip(r[0]["greedy"], r[1]["greedy"]))),
                                   bit_identical=bool(np.array_equal(a0, a1)))
        print(name, {k: v for k, v in res["models"][name].items()}, file=sys.stderr)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
