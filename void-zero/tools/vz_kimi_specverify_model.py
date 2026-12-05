"""VOID ZERO — bytes per accepted token for multi-token (speculative) verification on Kimi K3.1, from REAL routes.

A verify step runs Kimi once over k+1 tokens (the last accepted token + k draft tokens): every dense weight is read
ONCE for all of them, and each MoE layer reads the UNION of the experts its k+1 tokens route to.  The union sizes are
measured on the real routes of the whole-model run (prefill of 6 consecutive prompt tokens, results/kimi_k31/
gen_paris.json: every window of w consecutive tokens, w = 1..6).  Bytes per accepted token = (dense + union experts)
/ accepted tokens per step.  The acceptance length (AL) is NOT measured here (no drafter runs yet): the table is given
for several AL values; the published preview drafter reports AL 4.597 with 7 draft tokens on GSM8K at temperature 1.0
(vLLM, 8x GB300) - a different setting, quoted only as a reference point.  ARCH, not a measurement of speed.
"""
import json

EB = 17547264
R = json.load(open("results/kimi_k31/gen_paris.json"))["routes"]
C = json.load(open("results/kimi_k31/cost_model_decode.json"))["decode_token"]
P = json.load(open("results/kimi_k31/resident_plan_full_model.json"))
L = sorted(set(int(k.split("@")[0]) for k in R))
union = {}
for w in range(1, 7):
    tot = n = 0
    for l in L:
        ids = R[f"{l}@0"]["ids"]
        for s in range(0, 6 - w + 1):
            tot += len(set(e for t in ids[s:s + w] for e in t))
            n += 1
    union[w] = tot / n                     # mean experts per layer for a window of w tokens
dense = C["dense_GB_q8"]
res_gb = P["14"]["resident_bytes"] / 1e9
out = dict(label="ARCH from real routes (6-token prefill windows); AL not measured", experts_per_layer_by_window=
           {w: round(u, 2) for w, u in union.items()}, dense_GB=dense, resident_GB_14GiB=round(res_gb, 2), rows=[])
for w in range(1, 7):
    exp_gb = union[w] * len(L) * EB / 1e9
    for al in (1.0, 1.5, 2.0, 3.0, 4.597):
        if al > w:
            continue
        step = dense + exp_gb
        out["rows"].append(dict(verify_tokens=w, AL=al, step_GB=round(step, 1), GB_per_token=round(step / al, 1),
                                GB_per_token_with_residency=round((step - res_gb) / al, 1),
                                vs_plain_decode=round((dense + union[1] * len(L) * EB / 1e9) / (step / al), 2)))
print(json.dumps(out, indent=1))
json.dump(out, open("results/kimi_k31/specverify_bytes_model.json", "w"), indent=1)
