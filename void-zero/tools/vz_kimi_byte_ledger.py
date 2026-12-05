#!/usr/bin/env python3
"""VOID ZERO — exact byte ledger of one Kimi K3.1 Pro decode token (ARCH: exact tensor shapes from the checkpoint
headers; VOID packed sizes from vz_kimi_pack.q_bytes).  Splits the bytes a decode token must read by tensor role and
format (BF16 as stored, VOID Q8G64 + outlier split, VOID Q4G64 + outlier split) and adds the routed experts (MXFP4 as
stored, 16 per MoE layer, 17,547,264 B each).  Used to rank the byte-reduction levers before measuring them."""
import argparse, collections, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_kimi_hub as HUB  # noqa: E402
import vz_kimi_pack as KP  # noqa: E402

ROLE = [(r"embed_tokens", "embedding (rows only)"), (r"lm_head", "lm_head"),
        (r"self_attn\.(q_proj|k_proj|v_proj)", "kda.qkv"), (r"self_attn\.g_proj", "attn.gate"),
        (r"self_attn\.o_proj", "attn.o"), (r"self_attn\.(f_a_proj|f_b_proj|b_proj)", "kda.f/b"),
        (r"self_attn\.(q_a_proj|q_b_proj|kv_a_proj_with_mqa|kv_b_proj)", "mla.qkv"), (r"indexer", "dsa.indexer"),
        (r"shared_experts", "moe.shared_expert"), (r"routed_expert_(down|up)_proj", "moe.latent"),
        (r"block_sparse_moe\.gate\.weight", "moe.router"), (r"mlp\.(gate|up|down)_proj", "dense_mlp (layer 0)"),
        (r"_res_proj", "attn_res"), (r".", "norms / small")]


def role(n):
    for pat, r in ROLE:
        if re.search(pat, n):
            return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/kimi_k31/byte_ledger.json")
    a = ap.parse_args()
    h = HUB.KimiHub(threads=1)
    by = collections.defaultdict(lambda: dict(bf16=0, q8=0, q4=0, n=0))
    for n, t in h.T.items():
        if not n.startswith("language_model.") or ".experts." in n:
            continue
        r = role(n)
        if r == "embedding (rows only)":
            continue                                                     # one row per token: negligible
        bf = t["n"]
        two_d = len(t["shape"]) == 2 and t["shape"][0] > 1 and t["dtype"] == "BF16" and t["shape"][1] % 64 == 0
        by[r]["bf16"] += bf
        by[r]["q8"] += KP.q_bytes(t["shape"], "q8", 8) if two_d else bf
        by[r]["q4"] += KP.q_bytes(t["shape"], "q4", 8) if two_d else bf
        by[r]["n"] += 1
    moe_layers = sum(1 for n in h.T if n.endswith("block_sparse_moe.gate.weight"))
    eb = 17_547_264
    tot = {k: sum(v[k] for v in by.values()) for k in ("bf16", "q8", "q4")}
    rows = sorted(({"role": r, **{k: v[k] for k in ("bf16", "q8", "q4", "n")}} for r, v in by.items()),
                  key=lambda x: -x["q8"])
    res = dict(label="ARCH: exact checkpoint shapes; VOID packed sizes; one decode token (T = 1)",
               dense=rows, dense_total_GB={k: round(v / 1e9, 2) for k, v in tot.items()},
               experts=dict(moe_layers=moe_layers, per_token=16 * moe_layers, expert_bytes=eb,
                            GB=round(16 * moe_layers * eb / 1e9, 2)))
    for r in rows:
        print("%-24s %4d  bf16 %7.2f GB  q8 %7.2f GB  q4 %7.2f GB  (%.1f %% of q8 dense)" % (
            r["role"], r["n"], r["bf16"] / 1e9, r["q8"] / 1e9, r["q4"] / 1e9, 100 * r["q8"] / tot["q8"]))
    print("dense total", res["dense_total_GB"], "experts", res["experts"]["GB"], "GB")
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
