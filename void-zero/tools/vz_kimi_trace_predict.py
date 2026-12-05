#!/usr/bin/env python3
"""VOID EXPERT PREDICTOR — offline evaluation on REAL Kimi K3.1 routes (CPU, recall / precision / wasted bytes only).

Predicts the routed experts of layer l+1 of token p, at the moment layer l of token p has been routed, from the routes
of EARLIER tokens only (causal).  Methods (all re-implemented here in numpy; idea sources in
docs/research/EXTERNAL_PROJECTS_ANALYSIS.md):
  prev_token     : layer l+1 set of token p-1 (temporal reuse)
  frequency      : top-W of layer l+1 counts over tokens < p
  nearest_trace  : the earlier token q whose activation rows for layers <= l are most similar (cosine of the 0/1
                   expert-activation matrices, layers masked above l) -> q's layer l+1 set (MoE-Infinity style tracer)
  nearest_freq   : nearest-trace rows weighted by similarity, summed over all earlier tokens, top-W
Budget W experts fetched per layer; recall = |pred ∩ true| / 16, precision = |pred ∩ true| / W,
wasted bytes = (W - hits) x 17,547,264 B (Kimi MXFP4 expert size).  Data: one prompt, 8 positions x 92 MoE layers —
small; the numbers say whether a method is worth building, not its final accuracy.
"""
import argparse, json
import numpy as np

EXPERT_BYTES = 17_547_264


def load(path):
    z = np.load(path)
    keys, ids = z["keys"], z["ids"]
    layers = sorted(set(int(x) for x in keys[:, 0]))
    pos = sorted(set(int(x) for x in keys[:, 1]))
    E = z["logits"].shape[1]
    A = np.zeros((len(pos), len(layers), E), np.float32)          # token x layer x expert 0/1
    S = {}
    for (l, p), r in zip(keys, ids):
        li, pi = layers.index(int(l)), pos.index(int(p))
        A[pi, li, r] = 1.0
        S[(pi, li)] = set(int(e) for e in r)
    return A, S, layers, pos


def predict(method, A, S, p, li, W):
    nxt = li + 1
    if method == "prev_token":
        return set(sorted(S[(p - 1, nxt)])[:W]) if W >= 16 else set(list(S[(p - 1, nxt)])[:W])
    if method == "frequency":
        c = A[:p, nxt].sum(0)
        return set(np.argsort(-c, kind="stable")[:W].tolist())
    cur = A[p, :li + 1].reshape(-1)
    sims = []
    for q in range(p):
        v = A[q, :li + 1].reshape(-1)
        sims.append(float(cur @ v / (np.linalg.norm(cur) * np.linalg.norm(v) + 1e-12)))
    sims = np.array(sims)
    if method == "nearest_trace":
        q = int(np.argmax(sims))
        row = A[q, nxt] + 1e-3 * A[:p, nxt].sum(0)                # ties beyond 16 broken by frequency
        return set(np.argsort(-row, kind="stable")[:W].tolist())
    if method == "nearest_freq":
        row = (sims[:, None] * A[:p, nxt]).sum(0)
        return set(np.argsort(-row, kind="stable")[:W].tolist())
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--routes", default="results/kimi_k31/gen_paris_q8pack.router.npz")
    ap.add_argument("--out", default="results/kimi_k31/trace_predict.json")
    a = ap.parse_args()
    A, S, layers, pos = load(a.routes)
    res = dict(label="CPU offline; REAL Kimi K3.1 routes (one prompt, 8 positions x 92 MoE layers); causal",
               routes=a.routes, tokens=len(pos), moe_layers=len(layers), expert_bytes=EXPERT_BYTES, methods={})
    for m in ("prev_token", "frequency", "nearest_trace", "nearest_freq"):
        res["methods"][m] = {}
        for W in (16, 24, 32, 48):
            if m == "prev_token" and W != 16:
                continue
            hits = n = 0
            for p in range(1, len(pos)):
                for li in range(len(layers) - 1):
                    pr = predict(m, A, S, p, li, W)
                    hits += len(pr & S[(p, li + 1)])
                    n += 1
            res["methods"][m][f"W{W}"] = dict(recall=round(hits / (16 * n), 4), precision=round(hits / (W * n), 4),
                                               wasted_MB_per_layer=round((W - hits / n) * EXPERT_BYTES / 1e6, 1),
                                               predictions=n)
    print(json.dumps(res["methods"], indent=1))
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
