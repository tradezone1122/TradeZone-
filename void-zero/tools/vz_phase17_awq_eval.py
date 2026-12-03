#!/usr/bin/env python3
"""Phase 17: activation-aware 4-bit quantisation (q4aw) vs plain Q4G64 (q4) vs llama.cpp q4_0 (GGUF), OLMoE-1B-7B.

Reference for logit / token agreement: the same model with every matrix in Q8G64 (q8; rel. RMS error ~0.3%, the
closest-to-BF16 model this machine can run). MEASURED on this CPU. Each model runs in its own process (RAM mode).

Per model:
  * perplexity, 8 windows x 128 tokens (fresh context per window), on 6 token files. olmoe_en_wiki_eval and
    olmoe_code_eval were used to choose alpha (held-out *for the statistics*, not for alpha) and are reported apart;
    olmoe_ppl1024, olmoe_ar_wiki_eval, olmoe_chat_eval, olmoe_long_eval are untouched by any choice.
  * logits of the ppl1024 windows (every 4th position) vs q8: relative L2, top-1 agreement, mean KL(q8 || model).
  * 64 greedy tokens after olmoe_prompt64 vs q8: tokens identical before the first divergence, and overall.
  * speed: 1 warm-up + 5 runs of (64-token prefill + 32 decode steps); vz_repro statistics.
  * file size.
    python3 tools/vz_phase17_awq_eval.py --out results/phase17/awq_eval.json
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DD = "/home/user/models/data/"
VZM = "/home/user/models/vzm/"
MODELS = {"q8_reference": VZM + "olmoe-1b-7b-q8.vzm", "q4": VZM + "olmoe-1b-7b-q4.vzm",
          "q4aw": VZM + "olmoe-1b-7b-q4aw.vzm", "q4gptq": VZM + "olmoe-1b-7b-q4gptq.vzm", "gguf_q4_0": "/home/user/models/gguf/olmoe-1b-7b-0924-q4_0.gguf"}
HELD_OUT = ["olmoe_ppl1024.npy", "olmoe_ar_wiki_eval.npy", "olmoe_chat_eval.npy", "olmoe_long_eval.npy"]
SELECTION = ["olmoe_en_wiki_eval.npy", "olmoe_code_eval.npy"]

CHILD = r'''
import sys, json, time, os, numpy as np
sys.path.insert(0, sys.argv[1]); import vz_lib
path, out, files = sys.argv[2], sys.argv[3], sys.argv[4].split(",")
DD = "/home/user/models/data/"
if path.endswith(".gguf"):
    from llama_cpp import Llama
    llm = Llama(model_path=path, n_ctx=256, n_threads=4, n_threads_batch=4, logits_all=True, verbose=False, n_batch=128)
    st = {"pos": 0}
    def reset(): llm.reset()
    def fwd(toks, all_logits=False):
        llm.eval(toks); sc = np.array(llm.scores[: llm.n_tokens], dtype=np.float32)
        return sc[-len(toks):] if all_logits else sc[-1]
else:
    m = vz_lib.Model(path, mode=vz_lib.MODE_RAM, max_seq=256)
    st = {"pos": 0}
    def reset(): st["pos"] = 0
    def fwd(toks, all_logits=False):
        o = m.forward(toks, st["pos"], all_logits=all_logits); st["pos"] += len(toks); return o
res = {"ppl": {}}
keep = []
for f in files:
    ids = np.load(DD + f).tolist()
    nll, n = 0.0, 0
    for s in range(0, 1024, 128):
        w = ids[s:s + 128]
        reset(); lg = fwd(w, all_logits=True).astype(np.float64)
        mx = lg[:-1].max(1, keepdims=True)
        nll += float((np.log(np.exp(lg[:-1] - mx).sum(1)) + mx[:, 0] - lg[np.arange(127), w[1:]]).sum()); n += 127
        if f == "olmoe_ppl1024.npy": keep.append(lg[::4].astype(np.float32))
    res["ppl"][f] = float(np.exp(nll / n))
np.save(out, np.concatenate(keep))
p = np.load(DD + "olmoe_prompt64.npy").tolist()[:64]
reset(); lg = fwd(p); gen = []
for i in range(64):
    t = int(np.argmax(lg)); gen.append(t); lg = fwd([t])
res["greedy"] = gen
pre, dec = [], []
for r in range(6):
    reset(); t0 = time.perf_counter(); lg = fwd(p); t1 = time.perf_counter()
    for i in range(32): lg = fwd([int(np.argmax(lg))])
    t2 = time.perf_counter()
    if r: pre.append(64 / (t1 - t0)); dec.append(32 / (t2 - t1))
res["prefill_tok_s"] = pre; res["decode_tok_s"] = dec
print("JSON" + json.dumps(res))
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", default=",".join(MODELS))
    a = ap.parse_args()
    sys.path.insert(0, HERE)
    import vz_repro
    tmp = tempfile.mkdtemp(prefix="awq_eval_")
    res = dict(note="MEASURED on this CPU (4 vCPU Xeon, AVX-512 VNNI). ppl: 8 x 128-token windows per file; logits / "
                    "greedy agreement vs the Q8G64 model; speed: 1 warm-up + 5 runs (64-token prefill, 32 decode).",
               held_out_files=HELD_OUT, alpha_selection_files=SELECTION, models={}, manifest=vz_repro.manifest())
    for name in a.models.split(","):
        path = MODELS[name]
        if not os.path.exists(path):
            res["models"][name] = dict(status="BLOCKED", reason=f"{path} missing")
            continue
        lp = os.path.join(tmp, name + ".npy")
        env = dict(os.environ, OMP_NUM_THREADS="4")
        p = subprocess.run([sys.executable, "-c", CHILD, HERE, path, lp, ",".join(HELD_OUT + SELECTION)],
                           capture_output=True, text=True, env=env)
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("JSON")), None)
        if line is None:
            res["models"][name] = dict(status="FAILED", stderr=p.stderr[-1500:])
            print(name, "FAILED", p.stderr[-800:], file=sys.stderr)
            continue
        r = json.loads(line[4:])
        r["file_bytes"] = os.path.getsize(path)
        r["prefill_stats"] = vz_repro.stats(r["prefill_tok_s"])
        r["decode_stats"] = vz_repro.stats(r["decode_tok_s"])
        r["logits_file"] = lp
        res["models"][name] = r
        print(name, json.dumps({k: v for k, v in r.items() if k in ("ppl",)}), file=sys.stderr)
    ref = res["models"].get("q8_reference")
    if ref and "logits_file" in ref:
        L0 = np.load(ref["logits_file"]).astype(np.float64)
        for name, r in res["models"].items():
            if name == "q8_reference" or "logits_file" not in r:
                continue
            L = np.load(r["logits_file"]).astype(np.float64)
            V = min(L.shape[1], L0.shape[1])
            A, B = L0[:, :V], L[:, :V]
            rel = np.linalg.norm(A - B, axis=1) / np.linalg.norm(A, axis=1)
            pa = np.exp(A - A.max(1, keepdims=True)); pa /= pa.sum(1, keepdims=True)
            lb = B - B.max(1, keepdims=True); lb -= np.log(np.exp(lb).sum(1, keepdims=True))
            la = np.log(np.maximum(pa, 1e-300))
            kl = (pa * (la - lb)).sum(1)
            g0, g1 = ref["greedy"], r["greedy"]
            first = next((i for i, (x, y) in enumerate(zip(g0, g1)) if x != y), len(g0))
            r["vs_q8"] = dict(positions=int(A.shape[0]), vocab_compared=int(V), logits_rel_l2_mean=float(rel.mean()),
                              logits_rel_l2_max=float(rel.max()), top1_agreement=float((A.argmax(1) == B.argmax(1)).mean()),
                              kl_mean=float(kl.mean()), greedy_same_prefix=first,
                              greedy_same_total=int(sum(x == y for x, y in zip(g0, g1))), greedy_len=len(g0))
    q4, aw = res["models"].get("q4", {}), res["models"].get("q4aw", {})
    if "prefill_tok_s" in q4 and "prefill_tok_s" in aw:
        res["speed_q4_vs_q4aw"] = dict(prefill=vz_repro.compare(q4["prefill_tok_s"], aw["prefill_tok_s"]),
                                       decode=vz_repro.compare(q4["decode_tok_s"], aw["decode_tok_s"]))
    gq = res["models"].get("q4gptq", {})
    if "prefill_tok_s" in q4 and "prefill_tok_s" in gq:
        res["speed_q4_vs_q4gptq"] = dict(prefill=vz_repro.compare(q4["prefill_tok_s"], gq["prefill_tok_s"]),
                                         decode=vz_repro.compare(q4["decode_tok_s"], gq["decode_tok_s"]))
    for r in res["models"].values():
        r.pop("logits_file", None)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({n: dict(ppl=r.get("ppl"), vs_q8=r.get("vs_q8")) for n, r in res["models"].items()}, indent=1))


if __name__ == "__main__":
    main()
