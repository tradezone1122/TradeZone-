#!/usr/bin/env python3
"""VOID ZERO — expert-parallel (EP) placement analysis of Kimi K3.1 from the REAL routing of a real-weights run.

Input: the per-layer / per-position expert ids and weights the real model chose (tools/vz_kimi_generate.py output JSON,
"routes"). For NE engines (1, 3, 7) and two static placements of the 896 experts per layer (round-robin e % NE and
contiguous blocks), per forward (prefill of the prompt, then each decode step) and per MoE layer:
  * expert weight bytes each engine must read (distinct experts it hosts that were selected; 17,547,264 B per MXFP4
    expert = w1 + w3 + w2 packed + E8M0 scales, from the checkpoint headers) -> max / mean imbalance;
  * dispatch traffic: per token, the latent activation (3584 values) goes to every engine hosting >= 1 of its 16
    experts and one 3584-value partial sum comes back (fp32 and int8-x variants);
  * engines touched per token.
Labels: the routing is MEASURED (real model, real weights); bytes / imbalance are an ARCH-level count derived from it —
no cycles, no time. The multi-engine RTL cannot execute Kimi experts (MXFP4 QMV is not in the engine; decision D2).
    python3 tools/vz_kimi_ep_analysis.py results/kimi_k31/gen_paris.json results/kimi_k31/ep_analysis.json
"""
import json
import sys

import numpy as np

E, K, DL = 896, 16, 3584
EXPERT_BYTES = 17547264


def place(e, ne, kind):
    return e % ne if kind == "round_robin" else min(e * ne // E, ne - 1)


def main(src, out):
    d = json.load(open(src))
    fw = {}
    for key, v in d["routes"].items():
        l, p = (int(x) for x in key.split("@"))
        fw.setdefault(p, {})[l] = np.array(v["ids"], np.int64)
    res = dict(label="MEASURED routing (real Kimi K3.1, real weights: " + src.split("/")[-1] + "); ARCH-level byte counts "
                     "derived from it (no cycles / time); static expert placements", forwards={}, summary={})
    for ne in (1, 3, 7):
        for kind in ("round_robin", "contiguous"):
            tag = f"{ne}_engines_{kind}"
            rows = []
            for p in sorted(fw):
                for l in sorted(fw[p]):
                    ids = fw[p][l]                                   # [T][16]
                    T = ids.shape[0]
                    eng = np.vectorize(lambda e: place(e, ne, kind))(ids)
                    per_engine_experts = [len({int(e) for e in ids.ravel() if place(int(e), ne, kind) == g}) for g in range(ne)]
                    bytes_e = np.array(per_engine_experts) * EXPERT_BYTES
                    touched = [len(set(eng[t].tolist())) for t in range(T)]
                    per_tok_load = [np.bincount(eng[t], minlength=ne) for t in range(T)]
                    rows.append(dict(pos=p, layer=l, tokens=T, distinct_experts=len(set(ids.ravel().tolist())),
                                     max_engine_bytes=int(bytes_e.max()), mean_engine_bytes=float(bytes_e.mean()),
                                     imbalance=float(bytes_e.max() / bytes_e.mean()),
                                     engines_touched_mean=float(np.mean(touched)),
                                     max_experts_one_engine_one_token=int(max(x.max() for x in per_tok_load)),
                                     dispatch_bytes_fp32=int(sum(touched) * DL * 4 * (ne > 1)),
                                     dispatch_bytes_int8x=int(sum(touched) * DL * (1 + 4 / 64) * (ne > 1)),
                                     return_bytes_fp32=int(sum(touched) * DL * 4 * (ne > 1))))
            res["forwards"][tag] = rows
            dec = [r for r in rows if r["tokens"] == 1]
            pre = [r for r in rows if r["tokens"] > 1]
            s = dict(
                imbalance_mean_decode=round(float(np.mean([r["imbalance"] for r in dec])), 3) if dec else None,
                imbalance_max_decode=round(float(np.max([r["imbalance"] for r in dec])), 3) if dec else None,
                imbalance_mean_prefill=round(float(np.mean([r["imbalance"] for r in pre])), 3) if pre else None,
                engines_touched_per_token_decode=round(float(np.mean([r["engines_touched_mean"] for r in dec])), 2) if dec else None,
                max_experts_on_one_engine_for_one_token=int(max(r["max_experts_one_engine_one_token"] for r in rows)),
                critical_engine_expert_bytes_per_decode_token=int(sum(r["max_engine_bytes"] for r in dec) / max(1, len({r["pos"] for r in dec}))),
                dispatch_plus_return_bytes_per_decode_token_fp32=int(sum(r["dispatch_bytes_fp32"] + r["return_bytes_fp32"] for r in dec) / max(1, len({r["pos"] for r in dec}))),
                dispatch_plus_return_bytes_per_decode_token_int8x=int(sum(r["dispatch_bytes_int8x"] + r["return_bytes_fp32"] for r in dec) / max(1, len({r["pos"] for r in dec}))))
            res["summary"][tag] = s
            print(tag, s, flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
