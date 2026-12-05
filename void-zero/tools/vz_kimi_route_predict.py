"""VOID ZERO — can the routed experts of layer l+1 be known early enough to stream them while other work runs?
(SPEED-B2, CPU, REAL Kimi K3.1 weights and activations; no timing claims)

Runs the real model (BF16 reference path, tools/vz_kimi_real.py) on a real prompt for the first N layers, dumps every
layer's attention input and FFN input, and predicts the routed experts of layer l+1 with layer l+1's REAL router
(gate.weight + e_score_correction_bias, the same sigmoid / bias / top-k as the model, vz_route_sigmoid) applied to:
  * 'attn_in'  : the attention input of layer l+1   -> fetch can overlap layer l+1's attention
  * 'ffn_in_prev': the FFN input of layer l         -> fetch can overlap layer l's experts + layer l+1's attention
Prediction of width W (top-W of the predicted scores) is compared with the real top-16 set of every token:
recall = |true ∩ predicted| / 16, extra bytes = W / 16.
"""
import argparse, ctypes as C, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_kimi_real as R  # noqa: E402


def route(model, lg, bias, k):
    T, E = lg.shape
    ids = np.empty((T, k), np.int32)
    wt = np.empty((T, k), np.float32)
    R.chk(R.LIB.vz_route_sigmoid(T, E, k, R.P(np.ascontiguousarray(lg, np.float32)),
                                 R.P(np.ascontiguousarray(bias, np.float32)), 1, 1, 1, model.rscale, R.P(ids), R.P(wt)),
          "route")
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/kimi_k31/gen_paris.json")
    ap.add_argument("--layers", type=int, default=16)
    ap.add_argument("--out", default="results/kimi_k31/route_predict.json")
    a = ap.parse_args()
    m = R.KimiReal()
    ids = json.load(open(a.ref))["prompt_ids"]          # the exact token ids of the reference whole-model run
    dump = {l: {} for l in range(a.layers)}
    t0 = time.time()
    m.forward(ids, dump=dump, stop_after=a.layers)
    fwd_s = round(time.time() - t0, 1)
    T = len(ids)
    res = dict(label="CPU (real weights, real activations; recall only)", ref=a.ref, prompt_ids=ids, tokens=T, layers=a.layers,
               forward_s=fwd_s, widths=[16, 24, 32, 48], per_layer=[])
    agg = {}
    for l in range(1, a.layers - 1):
        n = l + 1
        g = f"{R.PFX}layers.{n}.block_sparse_moe."
        W = m.fetch([g + "gate.weight", g + "gate.e_score_correction_bias"])
        gw, bias = W[g + "gate.weight"], np.asarray(W[g + "gate.e_score_correction_bias"], np.float32)
        true = np.array([m.router_logits[(n, t)][1] for t in range(T)])
        row = dict(layer=n)
        for src, x in (("attn_in", dump[n]["attn_in"]), ("ffn_in_prev", dump[l]["ffn_in"]),
                       ("ffn_in_self", dump[n]["ffn_in"])):
            lg = m.mm(x, gw)
            for w in res["widths"]:
                p = route(m, lg, bias, w)
                rec = float(np.mean([len(set(true[t]) & set(p[t])) / m.k for t in range(T)]))
                row[f"{src}@{w}"] = round(rec, 4)
                agg.setdefault(f"{src}@{w}", []).append(rec)
        res["per_layer"].append(row)
        print(row, flush=True)
    res["mean_recall"] = {k: round(float(np.mean(v)), 4) for k, v in agg.items()}
    print(res["mean_recall"])
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
