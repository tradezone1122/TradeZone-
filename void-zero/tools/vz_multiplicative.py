#!/usr/bin/env python3
"""VOID MULTIPLICATIVE ACCELERATION ENGINE — one baseline, one ledger, no double counting (directive 2026-12-05 d).

1. OLD BASELINE (CPU, measured): the whole-model Kimi K3.1 decode token of results/kimi_k31/gen_paris.json (BF16,
   weights over the network, 93 layers, mean of decode steps 1-2).  Its per-layer trace gives the measured split:
   dense wait, expert fetch, expert compute, non-expert compute of KDA layers and of MLA/DSA layers, LM head, residual.
   The non-expert compute is divided into dense / attention / KDA / routing / quantisation / scheduling by the op shares
   of the CPU profile (results/kimi_k31/profile_ops.json, decode phases; the split is labelled ARCH).
2. CURRENT (CPU, measured): the same token after the Q8 pack (gen_paris_q8pack.json), same prompt, same container.
3. STAGES: every improvement is a transformation of ONE state (bytes per token, storage bandwidth, compute per
   category, overlap, tokens per pass).  Individual speed-up = the stage alone applied to the reference state of its
   platform; combined = all stages applied in order (each acts on what the previous left, so nothing is counted twice);
   interaction = combined / product of individual speed-ups (< 1 means the gains overlap).
4. AMDAHL: for every state, the bound if one category went to zero, and the floor of the part no stage touches.
Platforms are never mixed in one number without saying so: container (measured), laptop (ARCH: storage bandwidth is a
PARAMETER; the laptop is not measured), VOID weight-stationary engines (ARCH, results/kimi_k31/cim_model.json).
GPU row: PUB only (docs/VOID_ZERO_GPU_COMPARISON.md: 8 x GB300, TP8, batch 1, TPOT 9.35 ms) — not a fair comparison.
"""
import argparse, json, os

K = "results/kimi_k31/"
GPU_PUB_TPOT_S = 9.35e-3
UNION = [16, 27.4, 38.1, 47.8, 59.1, 69.0]          # real-route union of experts per MoE layer for T = 1..6 (S23)
CATS = ["memory_transfer", "weight_loading", "expert_execution", "dense_matrix", "attention", "kda", "moe_routing",
        "quantisation", "scheduling", "synchronisation"]


def load(n):
    p = K + n
    return json.load(open(p)) if os.path.exists(p) else None


def steps(run):
    """per decode step: measured whole-model components (s) and bytes"""
    out, cur = [], []
    for x in run["trace"]:
        if not isinstance(x, dict):
            continue
        if x.get("layer") == "forward":
            out.append((x, cur))
            cur = []
        else:
            cur.append(x)
    rows = []
    for fw, ls in out:
        if fw.get("T") != 1:
            continue
        L = [x for x in ls if isinstance(x.get("layer"), int)]
        g = lambda x, k: x.get(k) or 0  # noqa: E731
        other = lambda kinds: sum(x["compute_s"] - g(x, "expert_fetch_s") - g(x, "expert_compute_s")  # noqa: E731
                                  for x in L if (x["kind"] == "KDA") == kinds)
        lm = sum(x.get("seconds", 0) for x in ls if x.get("layer") == "lm_head")
        r = dict(wall=fw["seconds"], dense_wait=sum(g(x, "wait_s") for x in L),
                 expert_fetch=sum(g(x, "expert_fetch_s") for x in L),
                 expert_compute=sum(g(x, "expert_compute_s") for x in L),
                 other_kda_layers=other(True), other_mla_layers=other(False), lm_head=lm,
                 dense_GB=sum(g(x, "dense_bytes") for x in L) / 1e9, expert_GB=sum(g(x, "expert_bytes") for x in L) / 1e9)
        r["residual"] = r["wall"] - sum(r[k] for k in ("dense_wait", "expert_fetch", "expert_compute",
                                                        "other_kda_layers", "other_mla_layers", "lm_head"))
        rows.append(r)
    return {k: round(sum(r[k] for r in rows) / len(rows), 3) for k in rows[0]}


def op_shares(prof, with_quant):
    """CPU-measured op shares of the non-expert compute (decode phases of the profile)"""
    grp = {"dense_matrix": ("dense.", "bf16_numpy"), "attention": ("mla.", "attn_res"), "kda": ("kda.", "situ"),
           "moe_routing": ("moe.routing",), "quantisation": ("quantisation",), "scheduling": ("python glue",)}
    tot = {k: 0.0 for k in grp}
    for p in prof["phases"]:
        if p["T"] != 1:
            continue
        for op, s in p["ops"].items():
            for k, pre in grp.items():
                if op.startswith(pre) and (with_quant or k != "quantisation"):
                    tot[k] += s
    z = sum(tot.values())
    return {k: v / z for k, v in tot.items()}


def categorise(m, shares):
    nonexp = m["other_kda_layers"] + m["other_mla_layers"]
    c = {k: 0.0 for k in CATS}
    c["memory_transfer"] = m["expert_fetch"]
    c["weight_loading"] = m["dense_wait"]
    c["expert_execution"] = m["expert_compute"]
    for k, f in shares.items():
        c[k] += nonexp * f
    c["dense_matrix"] += m["lm_head"]
    c["synchronisation"] = max(0.0, m["residual"])
    return {k: round(v, 2) for k, v in c.items()}


# ---------------------------------------------------------------- laptop state model (ARCH)
def token_time(s):
    """one decode token on a storage-bound machine: bytes / bandwidth vs compute, overlapped or serial, per pass"""
    io = s["stream_GB"] / s["bw"]
    comp = s["compute_s"] * s["pass_compute_x"]
    t = (max(io, comp) if s["overlap"] else io + comp) + s["serial_s"]
    return t / s["tokens_per_pass"], io / s["tokens_per_pass"], comp / s["tokens_per_pass"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bw", default="2,4,7", help="laptop storage GB/s values (parameters, NOT measured)")
    ap.add_argument("--p", default="0.5,0.7,0.9", help="draft acceptance values (parameters)")
    ap.add_argument("--out", default=K + "multiplicative_ledger.json")
    ap.add_argument("--md", default=K + "multiplicative_ledger.md")
    a = ap.parse_args()
    old, cur, prof = load("gen_paris.json"), load("gen_paris_q8pack.json"), load("profile_ops.json")
    led, cost, cim = load("byte_ledger.json"), load("cost_model_decode.json"), load("cim_model.json")
    prec, ver, xa = load("precision_check.json"), load("verify_cost.json"), load("exec_arch.json")
    m0, m1 = steps(old), steps(cur)
    base = m0["wall"]
    c0 = categorise(m0, op_shares(prof, False))           # BF16 run: no on-the-fly quantisation
    c1 = categorise(m1, op_shares(prof, True))
    measured = [
        dict(stage="M0 old baseline: BF16, weights over the network (whole model, 93 layers)", label="CPU",
             latency_s=base, categories=c0, data_GB=round(m0["dense_GB"] + m0["expert_GB"], 2),
             accuracy="reference (' Paris' '.' ' Paris')", ram_GB=round(old["max_rss_mb"] / 1024, 1)),
        dict(stage="M1 VOID Q8 dense pack (on-the-fly) + VOID MXFP4 kernel (whole model)", label="CPU",
             latency_s=m1["wall"], categories=c1, data_GB=round(m1["dense_GB"] + m1["expert_GB"], 2),
             accuracy="same tokens; logits within Q8 error", ram_GB=round(cur["max_rss_mb"] / 1024, 1)),
    ]
    for r in measured:
        r["speedup_vs_old"] = round(base / r["latency_s"], 3)
        r["amdahl_bound_if_top_category_zero"] = round(
            base / (r["latency_s"] - max(r["categories"].values())), 3)
    # ------------------------------------------------------------ laptop (ARCH) — one reference state, stages in order
    dense = {"q8": sum(r["q8"] for r in led["dense"]) / 1e9, "q4": sum(r["q4"] for r in led["dense"]) / 1e9}
    expGB = 25.83
    resident = 15.03                                     # 14 GiB of dense weights held in RAM (R1 planner)
    cpu = cost["decode_token"]["cpu_compute_by_op_s"]
    comp0 = sum(cpu.values())                            # 28.5 s: CPU kernels without on-the-fly quantisation
    build = cpu.get("moe.expert_build (repack + copies)", 0)
    router = cpu.get("bf16_numpy (router, kv_b)", 0)
    q4_pass = []
    if prec:
        # strict gate (prefill phase only, before any routing flip accumulates): rel. error <= 3x the Q8 prefill error
        # and route agreement >= Q8 - 0.01.  The recorded gate (max over phases) passes every role because the Q8
        # baseline's own error is dominated by its last decode token; the strict gate is used here.
        q8 = prec["rows"][0]
        q4_pass = [r["config"][3:] for r in prec["rows"] if r["config"].startswith("q4:")
                   and r["rel_err_per_phase"][0] <= 3 * q8["rel_err_per_phase"][0]
                   and r["route_agreement"] >= q8["route_agreement"] - 0.01]
    role = {r["role"]: r for r in led["dense"]}
    q4_saved = sum((role[k]["q8"] - role[k]["q4"]) / 1e9 for k in q4_pass if k in role)
    x1 = None
    if xa:
        rr = {r["config"]: r for r in xa["rows"]}
        if "shortcut" in rr:
            x1 = rr["shortcut"]["total_s"] / rr["base"]["total_s"]
    vc = None
    if ver:
        c1v = ver["rows"][0]["compute_s"]
        vc = [r["compute_s"] / c1v for r in ver["rows"]]

    def ref():
        return dict(stream_GB=dense["q8"] + expGB, bw=None, compute_s=comp0, pass_compute_x=1.0, overlap=False,
                    serial_s=0.0, tokens_per_pass=1.0, resident_GB=0.0, quality="Q8: same tokens as BF16 (CPU)")

    def st_overlap(s):
        s["overlap"] = True
        s["quality"] = "overlap bit-identical (S19)"

    def st_resident(s):
        s["stream_GB"] -= resident
        s["resident_GB"] = resident
        s["quality"] = "residency bit-identical (R1)"

    def st_kernels(s):
        s["compute_s"] -= build                          # pre-packed experts: repack removed (pack store)
        if x1 is not None:
            s["compute_s"] -= router * (1 - min(1.0, x1))   # bounded by the router share
        s["quality"] = "kernels identical maths"

    def st_q4_gate(s):
        s["stream_GB"] -= q4_saved
        s["quality"] = "Q4 on gate-passing roles: %s (slice gate only; whole-model check pending)" % (", ".join(q4_pass) or "none")

    def st_q4_all(s):
        s["stream_GB"] -= dense["q8"] - dense["q4"] - q4_saved
        s["quality"] = "Q4 ALL dense: quality NOT proven"

    def make_mt(p, k):
        def st(s):
            E = (1 - p ** (k + 1)) / (1 - p)             # expected tokens per verify pass (k drafts, acceptance p)
            extra = (UNION[k] - UNION[0]) / 16 * expGB   # union of experts over k+1 tokens
            s["stream_GB"] += extra
            s["pass_compute_x"] = vc[k] if vc and k < len(vc) else (k + 1)   # measured c(T)/c(1) or worst case T
            s["tokens_per_pass"] = E
            s["quality"] = "multi-token verify exact (greedy, tested); acceptance p=%.1f ASSUMED" % p
        return st

    stages = [("L1 overlap I/O and compute (S19 + dense prefetch)", st_overlap),
              ("L2 dense residency 14 GiB (R1)", st_resident),
              ("L3 CPU kernels: pre-packed experts + X1 shortcut", st_kernels),
              ("L4 Q4 on roles passing the slice gate", st_q4_gate),
              ("L5 Q4 on ALL dense (quality not proven)", st_q4_all)]
    laptop = []
    for bw in [float(x) for x in a.bw.split(",")]:
        for p in [float(x) for x in a.p.split(",")]:
            best = None                                  # draft length k chosen on the full state (bytes matter)
            for kk in range(1, 6):
                s = ref(); s["bw"] = bw
                for _, f in stages:
                    f(s)
                make_mt(p, kk)(s)
                t = token_time(s)[0]
                if best is None or t < best[1]:
                    best = (kk, t)
            k = best[0]
            allst = stages + [("L6 multi-token verify + RAM drafter (k=%d, p=%.1f; compute per pass %s)" % (
                k, p, "measured c(T)/c(1)" if vc else "worst case T x"), make_mt(p, k))]
            s0 = ref(); s0["bw"] = bw
            t0 = token_time(s0)[0]
            rows, s = [dict(stage="L0 platform change only: Q8 pack store read from the laptop SSD instead of the network "
                                  "(NOT a VOID gain)", latency_s=round(t0, 3), io_s=round(token_time(s0)[1], 3),
                            compute_s=round(token_time(s0)[2], 3), stream_GB_per_token=round(s0["stream_GB"], 2),
                            ram_resident_GB=0.0, individual_speedup=1.0, combined_speedup=1.0,
                            speedup_vs_old_baseline=round(base / t0, 2), amdahl_bound_io_zero=round(
                                t0 / token_time(s0)[2], 2), gpu_gap_vs_PUB_x=round(t0 / GPU_PUB_TPOT_S, 0),
                            accuracy=s0["quality"])], ref()
            s["bw"] = bw
            prod = 1.0
            for name, f in allst:
                alone = ref(); alone["bw"] = bw
                f(alone)
                ind = t0 / token_time(alone)[0]
                prev = dict(s)
                f(s)
                t, io, comp = token_time(s)
                if name.startswith("L6") and t >= token_time(prev)[0]:
                    s = prev                                 # no net gain -> not adopted (standing rule)
                    t, io, comp = token_time(s)
                    s["quality"] = "NOT adopted at these parameters (no net gain); acceptance p=%.1f ASSUMED" % p
                prod *= ind
                rows.append(dict(stage=name, latency_s=round(t, 3), io_s=round(io, 3), compute_s=round(comp, 3),
                                 stream_GB_per_token=round(s["stream_GB"] / s["tokens_per_pass"], 2),
                                 ram_resident_GB=round(s["resident_GB"], 2), individual_speedup=round(ind, 3),
                                 combined_speedup=round(t0 / t, 3), speedup_vs_old_baseline=round(base / t, 2),
                                 amdahl_bound_io_zero=round(t0 / max(comp, 1e-9), 2),
                                 gpu_gap_vs_PUB_x=round(t / GPU_PUB_TPOT_S, 0), accuracy=s["quality"]))
            laptop.append(dict(bw_GBps=bw, p=p, k=k, reference_latency_s=round(t0, 3), stages=rows,
                               interaction=round((t0 / token_time(s)[0]) / prod, 3)))
    # ------------------------------------------------------------ VOID weight-stationary engines (ARCH)
    hw = []
    if cim:
        for g in cim["grid"]:
            if g["noc_GBps"] == 100 and g["sync_us"] == 1:
                t = g["token_ms_bound"] / 1e3
                hw.append(dict(engines=g["engines"], local_GBps=g["local_GBps"], latency_s=t,
                               speedup_vs_old_baseline=round(base / t, 0), gpu_gap_vs_PUB_x=round(t / GPU_PUB_TPOT_S, 2),
                               data_moved_MB=cim["weight_stationary_noc_MB"][str(g["engines"])],
                               resident_GB=round(cim["resident_capacity_GB"]["q4_dense"] +
                                                 cim["resident_capacity_GB"]["all_experts_mxfp4"], 1)))
    target = base / 1600
    res = dict(
        label="M rows CPU (measured, this container, whole model); L rows ARCH (laptop storage bandwidth and draft "
              "acceptance are PARAMETERS); H rows ARCH (VOID weight-stationary engines, cim_model); GPU PUB only",
        old_baseline_s=base, target_1600x_s=round(target, 4), measured=measured, laptop=laptop, void_hardware=hw,
        gpu_reference=dict(label="PUB", tpot_s=GPU_PUB_TPOT_S, setup="8 x GB300, TP8, batch 1, 32 K context",
                           gap_old_baseline_x=round(base / GPU_PUB_TPOT_S, 0)),
        inputs=dict(q4_roles_passing=q4_pass, q4_saved_GB=round(q4_saved, 2), verify_compute_ratio=vc, x1_ratio=x1,
                    cpu_compute_s=round(comp0, 2), dense_GB=dense, expert_GB=expGB, resident_GB=resident))
    json.dump(res, open(a.out, "w"), indent=1)
    open(a.md, "w").write(markdown(res))
    print("old baseline %.1f s; 1600x target %.3f s; GPU PUB %.2f ms (gap %.0fx)" %
          (base, target, GPU_PUB_TPOT_S * 1e3, base / GPU_PUB_TPOT_S))
    for r in measured:
        print(r["stage"], r["latency_s"], r["speedup_vs_old"], r["categories"])
    for L in laptop:
        last = L["stages"][-1]
        print("laptop bw %.0f p %.1f k %d: ref %.1f s -> %.2f s (%.1fx vs ref, %.1fx vs old), interaction %.2f" %
              (L["bw_GBps"], L["p"], L["k"], L["reference_latency_s"], last["latency_s"], last["combined_speedup"],
               last["speedup_vs_old_baseline"], L["interaction"]))
    for h in hw:
        print("VOID hw", h)


def markdown(r):
    o = ["# Multiplicative acceleration ledger (generated by tools/vz_multiplicative.py)", "",
         r["label"] + ".", "",
         "Old baseline %.1f s per decode token (CPU). 1600x target = %.3f s. GPU reference (PUB, not fair): TPOT %.2f ms"
         " on %s; gap of the old baseline %sx." % (r["old_baseline_s"], r["target_1600x_s"],
                                                   r["gpu_reference"]["tpot_s"] * 1e3, r["gpu_reference"]["setup"],
                                                   format(int(r["gpu_reference"]["gap_old_baseline_x"]), ",")), "",
         "## Measured (CPU, whole model, same prompt)", "",
         "| Stage | Latency s | vs old | " + " | ".join(CATS) + " | GB read | RAM GB | Accuracy |",
         "|---" * (6 + len(CATS)) + "|"]
    for m in r["measured"]:
        o.append("| %s | %.1f | %.3fx | %s | %.1f | %.1f | %s |" % (
            m["stage"], m["latency_s"], m["speedup_vs_old"], " | ".join("%.1f" % m["categories"][c] for c in CATS),
            m["data_GB"], m["ram_GB"], m["accuracy"]))
    o += ["", "Category split: memory transfer, weight loading, expert execution, LM head and residual are measured per "
          "layer; the non-expert compute is divided by the CPU profile's op shares (ARCH split).", ""]
    for L in r["laptop"]:
        o += ["## Laptop ARCH: storage %.0f GB/s, draft acceptance %.1f (both PARAMETERS)" % (L["bw_GBps"], L["p"]), "",
              "Reference (Q8 pack store, no overlap): %.2f s per token. Interaction (combined / product of individual) "
              "= %.2f." % (L["reference_latency_s"], L["interaction"]), "",
              "| Stage | Latency s | I/O s | Compute s | GB per token | RAM resident GB | Individual | Combined | vs old "
              "baseline | Amdahl bound (I/O = 0) | GPU gap (PUB) | Accuracy |", "|---" * 12 + "|"]
        for s in L["stages"]:
            o.append("| %s | %.2f | %.2f | %.2f | %.2f | %.1f | %.2fx | %.2fx | %.1fx | %.2fx | %sx | %s |" % (
                s["stage"], s["latency_s"], s["io_s"], s["compute_s"], s["stream_GB_per_token"], s["ram_resident_GB"],
                s["individual_speedup"], s["combined_speedup"], s["speedup_vs_old_baseline"],
                s["amdahl_bound_io_zero"], format(int(s["gpu_gap_vs_PUB_x"]), ","), s["accuracy"]))
        o.append("")
    if r["void_hardware"]:
        o += ["## VOID weight-stationary engines (ARCH, 100 GB/s NoC, 1 us sync)", "",
              "| Engines | Local GB/s per engine | Latency ms | vs old baseline | GPU gap (PUB) | NoC MB per token | "
              "Resident GB |", "|---" * 7 + "|"]
        for h in r["void_hardware"]:
            o.append("| %d | %.0f | %.2f | %sx | %.2fx | %.1f | %.1f |" % (
                h["engines"], h["local_GBps"], h["latency_s"] * 1e3, format(int(h["speedup_vs_old_baseline"]), ","),
                h["gpu_gap_vs_PUB_x"], h["data_moved_MB"], h["resident_GB"]))
    return "\n".join(o) + "\n"


if __name__ == "__main__":
    main()
