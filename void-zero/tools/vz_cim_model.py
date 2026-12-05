#!/usr/bin/env python3
"""X4 VOID COMPUTE-IN-MEMORY — data movement of one Kimi K3.1 Pro decode token: weight-moving vs weight-stationary.

ARCH model from the EXACT checkpoint shapes (every dense 2-D matrix; 16 routed experts per MoE layer, MXFP4 as
stored).  Two organisations:
  move-weights   (today: CPU / GPU / any engine fed from memory): every activated weight byte crosses the memory
                 interface once per token (Q8 dense / Q4 dense + MXFP4 experts).
  weight-stationary (VOID CIM / near-memory engines): every matrix lives row-sharded in the memory of S engines that
                 compute next to it; per matrix and token only the input vector (K x 2 B, broadcast to S engines) and
                 the output rows (M x 2 B) move over the NoC.  Routed experts live whole on one engine (EP placement).
Reports bytes moved per token for both, the ratio, and the time bound for a parameter grid (engines, local memory
bandwidth per engine, NoC bandwidth, per-layer synchronisation latency).  Nothing here is a hardware measurement.
"""
import argparse, json, os, re, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_kimi_hub as HUB  # noqa: E402
import vz_kimi_pack as KP  # noqa: E402

EXPERT_BYTES = 17_547_264


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/kimi_k31/cim_model.json")
    a = ap.parse_args()
    h = HUB.KimiHub(threads=1)
    mats, exp = [], {}
    for n, t in h.T.items():
        if not n.startswith("language_model.") or "embed_tokens" in n:
            continue
        if ".experts." in n:
            mm = re.search(r"layers\.(\d+)\..*experts\.(\d+)\.(w\d)\.weight_packed", n)
            if mm and mm.group(2) == "0":
                exp[(int(mm.group(1)), mm.group(3))] = (t["shape"][0], t["shape"][1] * 2)   # M, K (4-bit packed)
            continue
        if len(t["shape"]) == 2 and t["shape"][0] > 1 and t["dtype"] == "BF16":
            mats.append((n, t["shape"][0], t["shape"][1]))
    moe_layers = sorted({l for l, _ in exp})
    q8 = sum(KP.q_bytes((M, K), "q8", 8) if K % 64 == 0 else M * K * 2 for _, M, K in mats)
    q4 = sum(KP.q_bytes((M, K), "q4", 8) if K % 64 == 0 else M * K * 2 for _, M, K in mats)
    experts = 16 * len(moe_layers) * EXPERT_BYTES
    act_dense = lambda S: sum(K * 2 * S + M * 2 for _, M, K in mats)            # noqa: E731
    act_exp = sum(16 * (K * 2 + M * 2) for (l, w), (M, K) in exp.items())        # expert in/out (one engine each)
    # sharded experts: input broadcast to all S engines of the expert's group (upper bound used for the NoC term)
    import numpy as np
    z = np.load("results/kimi_k31/gen_paris_q8pack.router.npz")              # REAL routes (decode positions)
    keys, ids = z["keys"], z["ids"]
    maxpos = int(keys[:, 1].max())
    dec = [(int(l), r) for (l, p), r in zip(keys, ids) if int(p) == maxpos]   # one decode token, all MoE layers

    def ep_max_load(S):
        """sum over MoE layers of the busiest engine's expert count, whole-expert placement e % S (real routes)"""
        return sum(max(np.bincount(np.asarray(r) % S, minlength=S)) for _, r in dec)
    grid = []
    for S in (16, 64, 256):
        for local in (50e9, 100e9, 400e9):                                        # B/s per engine (LPDDR..HBM-class)
            for noc in (100e9, 1e12):
                for sync in (1e-6, 10e-6):
                    wt_dense = q4 / (S * local)                                   # row-sharded: balanced
                    wt_exp_ep = ep_max_load(S) * EXPERT_BYTES / local            # whole experts: busiest engine
                    wt_exp_sh = experts / (S * local)                             # experts row-sharded too
                    wt = wt_dense + min(wt_exp_ep, wt_exp_sh)
                    mv = (act_dense(S) + act_exp) / noc
                    lat = 93 * 6 * sync                                          # ~6 dependent steps per layer
                    grid.append(dict(engines=S, local_GBps=local / 1e9, noc_GBps=noc / 1e9, sync_us=sync * 1e6,
                                     dense_ms=round(wt_dense * 1e3, 3), expert_ep_ms=round(wt_exp_ep * 1e3, 3),
                                     expert_sharded_ms=round(wt_exp_sh * 1e3, 3), weight_read_ms=round(wt * 1e3, 3), noc_ms=round(mv * 1e3, 3),
                                     sync_ms=round(lat * 1e3, 3),
                                     token_ms_bound=round((max(wt, mv) + lat) * 1e3, 3)))
    res = dict(label="ARCH (exact shapes; parameterised hardware; no measurement)",
               move_weights_GB=dict(q8_dense_plus_experts=round((q8 + experts) / 1e9, 2),
                                    q4_dense_plus_experts=round((q4 + experts) / 1e9, 2)),
               weight_stationary_noc_MB={str(S): round((act_dense(S) + act_exp) / 1e6, 2) for S in (16, 64, 256)},
               reduction_x={str(S): round((q4 + experts) / (act_dense(S) + act_exp)) for S in (16, 64, 256)},
               resident_capacity_GB=dict(q4_dense=round(q4 / 1e9, 1),
                                         all_experts_mxfp4=round(896 * len(moe_layers) * EXPERT_BYTES / 1e9, 1),
                                         note="weight-stationary needs the WHOLE model resident across engines; "
                                              "a GPU system serving this model must hold it too (multi-GPU)"),
               decision="row-shard experts across engines (whole-expert EP placement is 3-20x slower on real routes)",
               dense_matrices=len(mats), moe_layers=len(moe_layers), grid=grid,
               laptop_reference=dict(note="move-weights on a 24 GB laptop: bytes / SSD bandwidth",
                                     q4_streamed_GB_after_14GiB_resident=round((q4 + experts - 14 * 2**30) / 1e9, 2)))
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "grid"}, indent=1))
    for g in grid:
        if g["noc_GBps"] == 1000 and g["sync_us"] == 1:
            print(g)


if __name__ == "__main__":
    main()
