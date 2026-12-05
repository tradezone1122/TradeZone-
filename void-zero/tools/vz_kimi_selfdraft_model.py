#!/usr/bin/env python3
"""ARCH: storage bytes per generated token for Kimi K3.1 speculative decoding on a storage-bound machine.

Inputs are VOID measurements: dense bytes per forward (Q8G64 + split: 58.04 GB), resident dense at 14 GiB (15.03 GB),
expert size 17,547,264 B, 92 MoE layers, and the REAL-route union curve of experts per layer for a verify window of
w positions (results/kimi_k31/specverify_bytes_model.json).  Compared:
  plain      : 1 token per full forward
  external   : a small drafter held in RAM (its weights are not re-read: 0 storage bytes per draft token) + verify
  self-draft : S2-MoE-style expert-sparse self-draft — every draft token is a Kimi forward that re-reads the
               non-resident dense weights plus D experts per layer, then the verify pass
Acceptance p is a parameter (i.i.d. model, expected tokens per round = (1 - p^(k+1)) / (1 - p)); the measured
acceptance of the self-draft on real weights is in results/kimi_k31/selfdraft_d*.json.
"""
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_spec_policy as SP  # noqa: E402

EB, L = 17_547_264, 92


def main():
    sv = json.load(open("results/kimi_k31/specverify_bytes_model.json"))
    U = {int(k): v for k, v in sv["experts_per_layer_by_window"].items()}
    dense, res = sv["dense_GB"] * 1e9, sv["resident_GB_14GiB"] * 1e9
    dense_rd = dense - res                                       # dense bytes actually read from storage per forward
    plain = dense_rd + 16 * L * EB
    rows = []
    for p in (0.5, 0.7, 0.8, 0.9):
        for k in (1, 2, 3, 4, 5):
            w = min(k + 1, 6)
            verify = dense_rd + U[w] * L * EB
            tok = SP.expected_tokens(p, k)
            r = dict(p=p, k=k, tokens_per_round=round(tok, 3), plain_GB_per_token=round(plain / 1e9, 1),
                     external_GB_per_token=round(verify / tok / 1e9, 1))
            for D in (2, 4):
                draft = k * (dense_rd + D * L * EB)
                r[f"selfdraft_D{D}_GB_per_token"] = round((draft + verify) / tok / 1e9, 1)
            r["external_gain_x"] = round(plain / (verify / tok), 2)
            r["selfdraft_D2_gain_x"] = round(plain * tok / (k * (dense_rd + 2 * L * EB) + verify), 2)
            rows.append(r)
    out = dict(label="ARCH from VOID measurements (dense bytes, residency, real-route union curve); acceptance p is "
                     "a parameter", dense_read_GB=round(dense_rd / 1e9, 2), plain_GB_per_token=round(plain / 1e9, 1),
               rows=rows,
               finding="With Kimi's dense weights (43 GB read per forward after residency) re-read for every draft "
                       "token, expert-sparse self-draft costs MORE bytes per token than plain decoding at every p and "
                       "k tested on a storage-bound machine; only a drafter that stays in RAM (or dense weights that "
                       "fit in fast memory, i.e. VOID hardware) gains.")
    for r in rows:
        print(r)
    print(out["finding"])
    json.dump(out, open("results/kimi_k31/selfdraft_bytes_model.json", "w"), indent=1)


if __name__ == "__main__":
    main()
