#!/usr/bin/env python3
"""VOID ADAPTIVE PRECISION — per-role Q4 / Q8 sensitivity on REAL Kimi K3.1 weights (CPU).

One process; every weight is read once over the network into a memo cache, then every precision configuration runs
the SAME work: the first N layers (default 4: KDA + dense MLP, KDA + MoE, KDA + MoE, MLA/DSA + MoE) for the prefill of
the reference prompt and D teacher-forced decode tokens.  Reference = the BF16 path (vz_kimi_real.KimiReal, weights as
stored).  Per configuration and phase: relative L2 error of the hidden state after layer N vs the reference, and the
MoE routing agreement (|top-16 ∩ reference top-16| / 16, averaged over MoE layers and tokens) — a routing flip is the
quality failure that matters most for an MoE.  Bytes per decode token of each configuration from the exact ledger
(ARCH; this container reads BF16 and packs on the fly, so bytes read here do not change).
A role passes when its routing agreement is >= the Q8 baseline's minus 0.01 and its hidden error is <= 3x the Q8
baseline's; passing is NECESSARY, not sufficient: adoption needs the whole-model token / logit check.
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_kimi_hub as HUB  # noqa: E402
import vz_kimi_pack as KP  # noqa: E402
import vz_kimi_real as R  # noqa: E402

ROLES = {
    "kda.qkv": r"self_attn\.(q_proj|k_proj|v_proj)\.weight$",
    "moe.shared_expert": r"shared_experts\.",
    "attn.gate": r"self_attn\.g_proj\.weight$",
    "attn.o": r"self_attn\.o_proj\.weight$",
    "moe.latent": r"routed_expert_(down|up)_proj\.weight$",
}


class MemoHub(HUB.KimiHub):
    """KimiHub whose raw reads are memoised for the life of the process (identical bytes; one network read), up to a
    byte cap (env VZ_MEMO_GB, default 5): reads beyond the cap are served from the network again (same bytes).  The
    uncapped memo of 4 layers + their experts (~20 GB) was OOM-killed in the 16 GB container (kept log)."""

    def __init__(self, cap_gb=None, **kw):
        super().__init__(**kw)
        self.memo = {}
        self.cap = int(float(cap_gb if cap_gb is not None else os.environ.get("VZ_MEMO_GB", "5")) * 1e9)
        self.held = 0

    def raw_many(self, names):
        miss = [n for n in names if n not in self.memo]
        got = super().raw_many(miss) if miss else {}
        for n, v in got.items():
            nb = getattr(v, "nbytes", None) or len(v)
            if self.held + nb <= self.cap:
                self.memo[n] = v
                self.held += nb
        return {n: (self.memo[n] if n in self.memo else got[n]) for n in names}


def run(model, ids, gen, layers, dec):
    hs = []
    for toks in [ids] + [[gen[i]] for i in range(dec)]:
        hs.append(np.array(model.forward(toks, stop_after=layers), np.float64))
    return hs, {k: v["ids"] for k, v in model.routes.items()}


def agree(r, ref):
    a = []
    for k, v in ref.items():
        for t, row in enumerate(v):
            a.append(len(set(row) & set(r[k][t])) / len(row))
    return float(np.mean(a))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/kimi_k31/gen_paris.json")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--decode", type=int, default=2)
    ap.add_argument("--out", default="results/kimi_k31/precision_check.json")
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    ids, gen = ref["prompt_ids"], ref["generated_ids"]
    hub = MemoHub()
    ledger = json.load(open("results/kimi_k31/byte_ledger.json"))
    role_bytes = {r["role"]: r for r in ledger["dense"]}
    q8_total = sum(r["q8"] for r in ledger["dense"])
    t = time.time()
    m = R.KimiReal(hub=hub, max_seq=len(ids) + a.decode + 8)
    H0, Rt0 = run(m, ids, gen, a.layers, a.decode)
    print("bf16 reference", round(time.time() - t, 1), "s", flush=True)
    cfgs = [("q8", "q8", None), ("q4_all", "q4", None)] + [("q4:" + k, "q8", {v: "q4"}) for k, v in ROLES.items()]
    rows = []
    for name, fmt, fmap in cfgs:
        t = time.time()
        mp = KP.KimiPacked(fmt=fmt, keep=8, fmt_map=fmap, hub=hub, max_seq=len(ids) + a.decode + 8)
        H, Rt = run(mp, ids, gen, a.layers, a.decode)
        err = [float(np.linalg.norm(h - h0) / np.linalg.norm(h0)) for h, h0 in zip(H, H0)]
        if name == "q8":
            dense = q8_total
        elif name == "q4_all":
            dense = sum(r["q4"] for r in ledger["dense"])
        else:
            rb = role_bytes[name[3:]]
            dense = q8_total - rb["q8"] + rb["q4"]
        rows.append(dict(config=name, rel_err_per_phase=[round(e, 6) for e in err], rel_err_max=round(max(err), 6),
                         route_agreement=round(agree(Rt, Rt0), 5), dense_GB_per_token=round(dense / 1e9, 2),
                         saved_GB_vs_q8=round((q8_total - dense) / 1e9, 2), seconds=round(time.time() - t, 1)))
        print(rows[-1], flush=True)
    base = rows[0]
    for r in rows[1:]:
        r["passes_slice_gate"] = bool(r["route_agreement"] >= base["route_agreement"] - 0.01
                                      and r["rel_err_max"] <= 3 * base["rel_err_max"])
    res = dict(label="CPU (real Kimi K3.1 weights, first %d layers, prefill + %d decode); bytes ARCH from the exact "
                     "ledger" % (a.layers, a.decode), reference="BF16 path (weights as stored)", rows=rows,
               rule="pass = route agreement >= q8 - 0.01 and hidden error <= 3x q8; necessary, not sufficient",
               hub=hub.stats(), max_rss_mb=R.rss_mb())
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
