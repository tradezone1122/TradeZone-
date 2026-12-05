#!/usr/bin/env python3
"""VOID ZERO — per-operation cost of the REAL Kimi K3.1 path (CPU measurement, real weights, real prompt).

Times every stage of the execution path on the first N layers (default 4: layer 0 = KDA + dense MLP, layers 1-2 =
KDA + MoE, layer 3 = MLA/DSA + MoE) for the prefill of the reference prompt and for decode tokens (teacher-forced with
the reference run's generated ids, so the same work is done as in greedy decoding):

  weight I/O        : network range reads of the BF16 / MXFP4 tensors (hub thread), wait of the compute thread
  quantisation      : on-the-fly BF16 -> Q8G64 (one-time on the target: PackStore)
  dense kernel      : vz_matmul on packed tensors, split by role (attention / shared expert / MoE latent / LM head ...)
  BF16 numpy        : the tensors kept BF16 (router, MLA kv_b)
  KDA               : conv1d, l2norm, gate, delta rule (vz_linattn), gated RMSNorm
  MLA / DSA         : indexer select, sparse latent attention, layernorm
  MoE               : routing (vz_route_sigmoid), expert fetch, expert tensor build (blob copies), expert matmuls, SiTU
  AttnRes           : block attention residuals
Every number here is CPU (this 4-core container, network weight reads); the model-wide totals are ARCH (per-layer
CPU times scaled by the layer counts of each kind).  Nothing here is a laptop / SSD / VOID-hardware measurement.
"""
import argparse
import collections
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_kimi_pack as KP  # noqa: E402
import vz_kimi_real as R  # noqa: E402

T_ = collections.defaultdict(float)          # category -> seconds (compute thread)
N_ = collections.Counter()
B_ = collections.Counter()                   # category -> weight bytes touched
CUR = {"phase": None}
PHASE = collections.defaultdict(lambda: collections.defaultdict(float))

LIBCAT = {"vz_linattn": "kda.delta_rule", "vz_k_conv": "kda.conv1d", "vz_k_l2norm": "kda.l2norm", "vz_k_gate": "kda.gate",
          "vz_k_rmsnorm_gated": "kda.out_norm", "vz_dsa_select": "mla.dsa_select", "vz_mla_sparse": "mla.sparse_attention",
          "vz_k_layernorm": "mla.indexer_norm", "vz_route_sigmoid": "moe.routing", "vz_k_situ_mul": "situ",
          "vz_k_attn_res": "attn_res"}


def add(cat, dt, nbytes=0):
    T_[cat] += dt
    N_[cat] += 1
    B_[cat] += nbytes
    if CUR["phase"]:
        PHASE[CUR["phase"]][cat] += dt


def wrap_lib():
    for name, cat in LIBCAT.items():
        f = getattr(R.LIB, name)

        def w(*a, _f=f, _c=cat):
            t = time.perf_counter()
            r = _f(*a)
            add(_c, time.perf_counter() - t)
            return r
        setattr(R.LIB, name, w)


def role(name):
    n = name or ""
    for k, v in (("lm_head", "dense.lm_head"), ("shared_experts", "dense.shared_expert"),
                 ("routed_expert_", "dense.moe_latent"), ("mlp.", "dense.mlp_layer0"), ("indexer", "dense.mla_indexer"),
                 ("self_attn.q_", "dense.attn_q"), ("self_attn.k_", "dense.attn_k"), ("self_attn.v_", "dense.attn_v"),
                 ("self_attn.kv_a", "dense.attn_kv_a"), ("self_attn.o_proj", "dense.attn_o"),
                 ("self_attn.g_proj", "dense.attn_gate"), ("self_attn.f_", "dense.kda_f"), ("self_attn.b_proj", "dense.kda_b")):
        if k in n:
            return v
    return "dense.other"


class Prof(KP.KimiPacked):
    def mm(self, x, w, rows=2048):
        t = time.perf_counter()
        q0, k0 = self.pstat["quant_s"], self.pstat["kernel_s"]
        y = super().mm(x, w, rows)
        dt = time.perf_counter() - t
        if isinstance(w, (KP.LazyPacked, KP.Packed)):
            dq = self.pstat["quant_s"] - q0
            dk = self.pstat["kernel_s"] - k0
            add("quantisation (one-time on target)", dq)
            add(role(getattr(w, "name", None)), dk, getattr(w, "nbytes", 0))
            add("python glue", max(dt - dq - dk, 0.0))
        else:
            add("bf16_numpy (router, kv_b)", dt, int(np.asarray(w).nbytes))
        return y

    def fetch(self, names):
        return super().fetch(names)

    def ffn(self, l, x, W, st):
        t = time.perf_counter()
        y = super().ffn(l, x, W, st)
        dt = time.perf_counter() - t
        if "expert_fetch_s" in st:
            add("moe.expert_fetch (network, blocking)", st["expert_fetch_s"], st["expert_bytes"])
        return y


class MXT(R.MX):
    def __init__(self, packed, scale):
        t = time.perf_counter()
        super().__init__(packed, scale)
        add("moe.expert_build (repack + copies)", time.perf_counter() - t, self.blob.nbytes)

    def __call__(self, x):
        t = time.perf_counter()
        y = super().__call__(x)
        add("moe.expert_matmul (MXFP4)", time.perf_counter() - t)
        return y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/kimi_k31/gen_paris.json")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--decode", type=int, default=2)
    ap.add_argument("--fmt", default="q8")
    ap.add_argument("--out", default="results/kimi_k31/profile_ops.json")
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    ids, gen = ref["prompt_ids"], ref["generated_ids"]
    wrap_lib()
    R.MX = MXT
    m = Prof(fmt=a.fmt, keep=8, max_seq=len(ids) + a.decode + 8)
    res = dict(label="CPU (4-core container; weights over the network); model totals ARCH (scaled per layer kind)",
               layers=a.layers, fmt=a.fmt, prompt_ids=ids, decode_ids=gen[:a.decode], phases=[])
    feeds = [("prefill", ids)] + [(f"decode{i + 1}", [gen[i]]) for i in range(a.decode)]
    for ph, toks in feeds:
        CUR["phase"] = ph
        h0 = m.hub.stats()
        n0 = len(m.trace)
        t = time.perf_counter()
        m.forward(toks, stop_after=a.layers)
        wall = time.perf_counter() - t
        h1 = m.hub.stats()
        tr = m.trace[n0:]
        wait = sum(x["wait_s"] for x in tr)
        PHASE[ph]["weight_io.wait (dense prefetch not hidden)"] += wait
        res["phases"].append(dict(phase=ph, T=len(toks), wall_s=round(wall, 2), wait_s=round(wait, 2),
                                  net_bytes=h1["bytes"] - h0["bytes"], net_s=round(h1["seconds"] - h0["seconds"], 2),
                                  per_layer=[dict(layer=x["layer"], kind=x["kind"], wait_s=x["wait_s"],
                                                  compute_s=x["compute_s"], dense_bytes=x["dense_bytes"],
                                                  expert_fetch_s=x.get("expert_fetch_s"), experts=x.get("experts"),
                                                  expert_bytes=x.get("expert_bytes")) for x in tr],
                                  ops={k: round(v, 4) for k, v in sorted(PHASE[ph].items(), key=lambda kv: -kv[1])}))
        print(ph, round(wall, 1), "s", {k: round(v, 2) for k, v in sorted(PHASE[ph].items(), key=lambda kv: -kv[1])[:12]},
              flush=True)
    res["totals"] = {k: dict(s=round(T_[k], 3), calls=N_[k], weight_bytes=B_[k]) for k in sorted(T_, key=lambda k: -T_[k])}
    res["pstat"] = {k: round(v, 3) if isinstance(v, float) else v for k, v in m.pstat.items()}
    res["max_rss_mb"] = R.rss_mb()
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
