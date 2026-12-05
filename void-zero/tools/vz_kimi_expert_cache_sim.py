"""VOID ZERO — expert-cache policy simulation on the REAL Kimi K3.1 routes of a whole-model run (CPU, no timing).

Replays the per-layer routed-expert sets recorded in results/kimi_k31/gen_paris.json (prefill of 6 tokens, then
2 decode tokens) through cache policies under a RAM budget and reports the hit rate per step.  Expert size is the
measured MXFP4 size (w1+w2+w3 packed+scale).  Only 3 positions are available, so the numbers are an indication,
not a long-generation measurement.
"""
import argparse, collections, json

EB = 17547264


def sets(R):
    pos = sorted(set(int(k.split("@")[1]) for k in R))
    L = sorted(set(int(k.split("@")[0]) for k in R))
    return pos, L, {(l, p): sorted(set(x for r in R[f"{l}@{p}"]["ids"] for x in r)) for l in L for p in pos}


def sim(pos, L, S, budget, policy):
    cap = int(budget // EB)
    out = []
    lru = collections.OrderedDict()
    q = max(cap // len(L), 0)
    per = {l: collections.OrderedDict() for l in L}
    pinned = set(L[: cap // 16]) if policy == "layer_pinned" else set()
    for p in pos:
        h = m = 0
        for l in L:
            for e in S[(l, p)]:
                if policy == "global_lru":
                    hit = (l, e) in lru
                    if hit:
                        lru.move_to_end((l, e))
                    else:
                        lru[(l, e)] = 1
                        if len(lru) > cap:
                            lru.popitem(last=False)
                elif policy == "per_layer_lru":
                    c = per[l]
                    hit = e in c
                    if hit:
                        c.move_to_end(e)
                    else:
                        c[e] = 1
                        if len(c) > q:
                            c.popitem(last=False)
                else:  # layer_pinned: whole layers (16 experts of the latest token each) kept, chosen statically
                    c = per[l]
                    hit = e in c
                    if l in pinned:
                        c[e] = 1
                        c.move_to_end(e)
                        while len(c) > 16:
                            c.popitem(last=False)
                h += hit
                m += not hit
        out.append(dict(pos=p, hits=h, misses=m, hit_rate=round(h / (h + m), 4),
                        miss_bytes=m * EB))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="results/kimi_k31/gen_paris.json")
    ap.add_argument("--out", default="results/kimi_k31/expert_cache_sim.json")
    a = ap.parse_args()
    pos, L, S = sets(json.load(open(a.run))["routes"])
    res = dict(label="ARCH (replay of real routes, no timing)", run=a.run, expert_bytes=EB, moe_layers=len(L),
               positions=pos, unbounded=sim(pos, L, S, 1 << 62, "global_lru"), budgets={})
    for gb in (4, 8, 12, 16):
        res["budgets"][gb] = {pol: sim(pos, L, S, gb << 30, pol) for pol in ("global_lru", "per_layer_lru", "layer_pinned")}
        print(gb, "GB", {k: [r["hit_rate"] for r in v] for k, v in res["budgets"][gb].items()})
    print("unbounded", [r["hit_rate"] for r in res["unbounded"]])
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
