#!/usr/bin/env python3
"""VOID TOKEN DRAFTER — expert-sparse self-draft on REAL Kimi K3.1 weights (CPU).  Idea: S2-MoE (expert-sparse self
drafting + routing capture), re-implemented in VOID's executor (tools/vz_kimi_real.py draft_experts).

One teacher-forced forward over prompt + the first G reference generated tokens with only D of the 16 routed experts
computed per token (full top-16 still routed and recorded).  Compared with the reference run of the SAME pack
configuration (gen_paris_q8pack: dense Q8G64 + outlier split, all 16 experts):
  * draft acceptance proxy : draft argmax at the last G+1 positions == reference greedy tokens; top-10 overlap and
                             max |logit delta| vs the reference logits
  * routing capture        : recall of the draft pass's recorded top-16 vs the reference top-16, per (layer, position)
                             = how well a draft pass predicts the verify pass's experts
  * expert bytes           : experts fetched by the draft pass vs the full pass (dense bytes are the same in both)
Labels: CPU (this container, weights over the network).  One prompt: indicative, not a benchmark.
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_kimi_pack as KP  # noqa: E402
import vz_kimi_real as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/kimi_k31/gen_paris_q8pack.json")
    ap.add_argument("--ref-routes", default="results/kimi_k31/gen_paris_q8pack.router.npz")
    ap.add_argument("--draft-experts", type=int, default=4)
    ap.add_argument("--gen", type=int, default=2)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or f"results/kimi_k31/selfdraft_d{a.draft_experts}.json"
    ref = json.load(open(a.ref))
    ids, gen = ref["prompt_ids"], ref["generated_ids"]
    toks = ids + gen[:a.gen]
    rows = list(range(len(ids) - 1, len(toks)))                 # positions predicting gen[0..G]
    m = KP.KimiPacked(fmt="q8", keep=8, max_seq=len(toks) + 4, draft_experts=a.draft_experts)
    t = time.time()
    logits = m.forward(toks, logits_rows=rows)
    wall = time.time() - t
    res = dict(label="CPU (real Kimi K3.1 weights over the network); expert-sparse self-draft; one prompt",
               draft_experts=a.draft_experts, tokens=toks, rows=rows, wall_s=round(wall, 1), positions=[])
    for i, r in enumerate(rows):
        lr = np.load(a.ref.replace(".json", f".step{i}.logits.npy"))
        ld = logits[i]
        res["positions"].append(dict(pos=r, ref_token=int(gen[i]), draft_token=int(ld.argmax()),
                                     accepted=bool(int(ld.argmax()) == int(gen[i])),
                                     top10_overlap=len(set(np.argsort(-ld)[:10]) & set(np.argsort(-lr)[:10])),
                                     max_abs_logit_delta=round(float(np.abs(ld - lr).max()), 4)))
    z = np.load(a.ref_routes)
    refr = {(int(l), int(p)): set(int(e) for e in r) for (l, p), r in zip(z["keys"], z["ids"])}
    rec = []
    for (l, p0), v in m.routes.items():
        for t_, r in enumerate(v["ids"]):
            k = (int(l), int(p0) + t_)
            if k in refr:
                rec.append((k[0], k[1], len(set(r) & refr[k]) / 16.0))
    rec = np.array(rec)
    res["routing_capture"] = dict(pairs=int(len(rec)), mean_recall=round(float(rec[:, 2].mean()), 4),
                                  min_recall=round(float(rec[:, 2].min()), 4),
                                  per_position={int(p): round(float(rec[rec[:, 1] == p, 2].mean()), 4)
                                                for p in sorted(set(rec[:, 1].astype(int)))})
    moe = [x for x in m.trace if "experts" in x]
    res["expert_bytes_draft"] = int(sum(x["expert_bytes"] for x in moe))
    res["experts_draft"] = int(sum(x["experts"] for x in moe))
    res["hub"] = m.hub.stats()
    res["max_rss_mb"] = R.rss_mb()
    print(json.dumps({k: v for k, v in res.items() if k != "tokens"}, indent=1))
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main()
