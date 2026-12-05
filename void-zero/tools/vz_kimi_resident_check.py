"""VOID ZERO — SPEED-R1 check on REAL Kimi K3.1 weights (CPU): dense residency planner.

Two runs of the first N layers, prefill of the reference prompt + D teacher-forced decode tokens (the reference run's
generated ids): A = no residency, B = residency budget G GiB (plan_residency over those N layers).  Checks: hidden
state of every phase bit-identical A vs B; weight bytes read per decode phase reduced by the resident bytes; time.
"""
import argparse, json, os, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_kimi_pack as KP  # noqa: E402
import vz_kimi_real as R  # noqa: E402


def run(ids, gen, layers, dec, gb):
    m = KP.KimiPacked(fmt="q8", keep=8, resident_gb=gb, max_seq=len(ids) + dec + 8)
    m.L_plan = layers
    if gb:                                      # plan only over the layers this check runs
        full_L = m.L
        m.L = layers
        m.pin, m.rplan = KP.plan_residency(m, int(gb * 2 ** 30), "q8", 8)
        m.L = full_L
    out = []
    for ph, toks in [("prefill", ids)] + [(f"decode{i + 1}", [gen[i]]) for i in range(dec)]:
        h0 = m.hub.stats()["bytes"]
        q0 = m.pstat["quant_s"]
        t = time.perf_counter()
        h = m.forward(toks, stop_after=layers)
        out.append(dict(phase=ph, wall_s=round(time.perf_counter() - t, 2), read_bytes=m.hub.stats()["bytes"] - h0,
                        quant_s=round(m.pstat["quant_s"] - q0, 2), hidden=h))
    return m, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/kimi_k31/gen_paris.json")
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--decode", type=int, default=2)
    ap.add_argument("--gb", type=float, default=1.5)
    ap.add_argument("--out", default="results/kimi_k31/resident_check.json")
    a = ap.parse_args()
    ref = json.load(open(a.ref))
    ids, gen = ref["prompt_ids"], ref["generated_ids"]
    _, A = run(ids, gen, a.layers, a.decode, 0)
    mB, B = run(ids, gen, a.layers, a.decode, a.gb)
    res = dict(label="CPU (real weights over the network); first N layers", layers=a.layers, budget_gib=a.gb,
               plan=mB.rplan, resident_now_bytes=int(sum(v.nbytes for v in mB.resident.values())),
               phases=[], max_rss_mb=R.rss_mb())
    for x, y in zip(A, B):
        res["phases"].append(dict(phase=x["phase"], identical=bool(np.array_equal(x["hidden"], y["hidden"])),
                                  read_bytes_A=x["read_bytes"], read_bytes_B=y["read_bytes"],
                                  saved_bytes=x["read_bytes"] - y["read_bytes"], wall_A=x["wall_s"], wall_B=y["wall_s"],
                                  quant_A=x["quant_s"], quant_B=y["quant_s"]))
    print(json.dumps({k: v for k, v in res.items()}, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)
    sys.exit(0 if all(p["identical"] for p in res["phases"]) else 1)


if __name__ == "__main__":
    main()
