#!/usr/bin/env python3
"""VOID ZERO — S15 unified Kimi K3.1 Pro benchmark harness (fixed protocol, before / after).

Protocol (fixed): the reference prompt and its reference generated tokens (`results/kimi_k31/gen_paris.json`), prefill of
the prompt, then D teacher-forced decode steps (the reference tokens, so every configuration does identical work);
the same executor (`vz_kimi_pack.KimiPacked`, VOID Q8G64 dense + outlier split, MXFP4 experts) and the same settings
except the feature under test.  Every configuration x round runs in its OWN process (clean peak RSS, clean caches,
clean CPU accounting); rounds alternate the configuration order to spread network / disk noise.

Two scopes:
  --layers N  : the first N layers (a slice; prefill / decode numbers are labelled 'slice', no TTFT / tokens/s claim
                for the whole model),
  --layers 0  : the whole model (93 layers + LM head): TTFT, TPOT, tokens/s, tokens and logits vs the reference.

Metrics per phase and configuration: wall time, prefill tokens/s, decode TPOT and tokens/s, TTFT (whole model),
peak RAM (VmHWM), bytes read and read bandwidth (weight hub: network here, SSD on the laptop), CPU utilisation
(user+sys / wall / cores), expert wait, dense wait, prefetch hits / cancelled / wasted, accuracy (hidden-state or logits
SHA-256 vs the baseline configuration, and vs the reference run in whole-model mode), energy (only if a RAPL counter is
readable; otherwise null with the reason), GPU fields (null: no GPU here; protocol in docs/VOID_ZERO_GPU_COMPARISON.md).
Label of every number: CPU (this machine).  Configurations: see CONFIGS.
"""
import argparse, hashlib, json, os, resource, subprocess, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

CONFIGS = {
    "blocking": dict(async_experts=False),                        # pre-S19 path
    "s19": dict(async_experts=True, expert_chunk=4),              # non-blocking expert fetch (S19 / S19b)
    "s19_admit": dict(async_experts=True, expert_chunk=4, admission=dict(p_min=0.3)),   # + S25 prefetch admission
    "s19_admit_p0": dict(async_experts=True, expert_chunk=4, admission=dict(p_min=0.0)),  # admission, window bound only
    "s19_coal": dict(async_experts=True, expert_chunk=4, hub=dict(coalesce=True)),          # + coalesced reads
    "s19_prio": dict(async_experts=True, expert_chunk=4, hub=dict(priority=True)),          # + demand-first I/O
    "s19_io": dict(async_experts=True, expert_chunk=4, hub=dict(coalesce=True, priority=True)),  # + both
    "s19_io_admit": dict(async_experts=True, expert_chunk=4, hub=dict(coalesce=True, priority=True),
                         admission=dict(p_min=0.3)),
}


def rapl_uj():
    for p in ("/sys/class/powercap/intel-rapl:0/energy_uj", "/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj"):
        try:
            return int(open(p).read())
        except OSError:
            pass
    return None


def worker(a):
    import vz_kimi_pack as KP
    import vz_kimi_real as R
    from vz_prefetch_admission import PrefetchAdmission
    ref = json.load(open(a.ref))
    ids, gen = ref["prompt_ids"], ref["generated_ids"]
    kw = dict(CONFIGS[a.worker])
    adm = kw.pop("admission", None)
    hubo = kw.pop("hub", None)
    if hubo is not None:
        import vz_kimi_hub as HUB
        kw["hub"] = HUB.KimiHub(**hubo)
    if adm is not None:
        kw["admission"] = PrefetchAdmission(**adm)
    m = KP.KimiPacked(fmt="q8", keep=8, resident_gb=a.resident_gb, max_seq=len(ids) + a.decode + 8, **kw)
    whole = a.layers == 0
    phases = []
    e0, t_start = rapl_uj(), time.perf_counter()
    for ph, toks in [("prefill", ids)] + [(f"decode{i + 1}", [gen[i]]) for i in range(a.decode)]:
        n0 = len(m.trace)
        h0 = m.hub.stats()
        r0 = resource.getrusage(resource.RUSAGE_SELF)
        t = time.perf_counter()
        out = m.forward(toks) if whole else m.forward(toks, stop_after=a.layers)
        wall = time.perf_counter() - t
        r1 = resource.getrusage(resource.RUSAGE_SELF)
        h1 = m.hub.stats()
        tr = [x for x in m.trace[n0:] if isinstance(x, dict) and "experts" in x]
        cpu = (r1.ru_utime - r0.ru_utime) + (r1.ru_stime - r0.ru_stime)
        arr = np.ascontiguousarray(out, np.float32)
        rec = dict(phase=ph, tokens=len(toks), wall_s=round(wall, 3), cpu_s=round(cpu, 2),
                   io_requests=h1.get("requests", 0) - h0.get("requests", 0),
                   cpu_util=round(cpu / max(wall, 1e-9) / os.cpu_count(), 3),
                   bytes_read=h1["bytes"] - h0["bytes"],
                   read_MBps=round((h1["bytes"] - h0["bytes"]) / max(wall, 1e-9) / 1e6, 1),
                   expert_wait_s=round(sum(x["expert_fetch_s"] for x in tr), 2),
                   dense_wait_s=round(sum(x.get("wait_s", 0) for x in m.trace[n0:] if isinstance(x, dict)), 2),
                   experts=sum(x["experts"] for x in tr),
                   pf_issued=sum(x.get("pf_issued", 0) for x in tr), pf_hits=sum(x.get("pf_hits", 0) for x in tr),
                   pf_cancelled=sum(x.get("pf_cancelled", 0) for x in tr),
                   pf_wasted=sum(x.get("pf_wasted", 0) for x in tr),
                   out_sha256=hashlib.sha256(arr.tobytes()).hexdigest())
        if whole:
            rec["argmax"] = int(np.argmax(arr[-1]))
            i = len(phases)
            refp = os.path.join(os.path.dirname(a.ref), f"gen_paris_q8pack.step{i}.logits.npy")
            if os.path.exists(refp):
                rl = np.load(refp).reshape(-1)
                rec["max_abs_logit_delta_vs_ref"] = float(np.abs(arr[-1].reshape(-1) - rl).max())
        phases.append(rec)
        print(a.worker, ph, rec["wall_s"], "s", rec["bytes_read"] // 10**6, "MB", flush=True)
    e1 = rapl_uj()
    res = dict(config=a.worker, settings=CONFIGS[a.worker], layers=a.layers or "all", decode=a.decode,
               resident_gb=a.resident_gb, total_s=round(time.perf_counter() - t_start, 2), phases=phases,
               peak_rss_mb=R.rss_mb(),
               energy_J=None if e0 is None or e1 is None else round((e1 - e0) / 1e6, 1),
               energy_note=None if e0 is not None else "no RAPL energy counter readable in this container",
               prefetch_state=None if m.admission is None else dict(
                   rank_hit=m.admission.hit[:16].tolist(), rank_issued=m.admission.iss[:16].tolist()))
    json.dump(res, open(a.out, "w"), indent=1)


def summarise(runs, base, whole, prompt_tokens):
    cfgs = list(dict.fromkeys(r["config"] for r in runs))
    out = {}
    for c in cfgs:
        rs = [r for r in runs if r["config"] == c]
        ph = {}
        for i, p in enumerate(rs[0]["phases"]):
            vals = {k: [r["phases"][i][k] for r in rs] for k in ("wall_s", "cpu_util", "bytes_read", "read_MBps",
                                                                  "expert_wait_s", "dense_wait_s", "pf_issued", "io_requests",
                                                                  "pf_hits", "pf_cancelled", "pf_wasted")}
            ph[p["phase"]] = {k: dict(mean=round(float(np.mean(v)), 3), min=round(float(np.min(v)), 3),
                                      max=round(float(np.max(v)), 3)) for k, v in vals.items()}
        pre = ph["prefill"]["wall_s"]["mean"]
        dec = [v["wall_s"]["mean"] for k, v in ph.items() if k.startswith("decode")]
        tpot = float(np.mean(dec)) if dec else None
        out[c] = dict(rounds=len(rs), phases=ph,
                      prefill_s=pre, prefill_tok_per_s=round(prompt_tokens / pre, 4),
                      tpot_s=None if tpot is None else round(tpot, 3),
                      decode_tok_per_s=None if not tpot else round(1 / tpot, 5),
                      ttft_s=pre if whole else None,
                      end_to_end_s=round(float(np.mean([r["total_s"] for r in rs])), 2),
                      peak_rss_mb=max(r["peak_rss_mb"] for r in rs),
                      total_bytes_read=int(np.mean([sum(p["bytes_read"] for p in r["phases"]) for r in rs])),
                      energy_J=None, gpu=dict(peak_vram=None, note="no GPU in this environment"),
                      identical_to_baseline=all(r["phases"][i]["out_sha256"] == b
                                                for r in rs for i, b in enumerate(base)),
                      identical_across_rounds=len({tuple(p["out_sha256"] for p in r["phases"]) for r in rs}) == 1)
        if whole:
            out[c]["argmax"] = [p["argmax"] for p in rs[0]["phases"]]
    b = out[cfgs[0]]
    for c in cfgs[1:]:
        o = out[c]
        o["vs_" + cfgs[0]] = dict(
            prefill_change_pct=round(100 * (o["prefill_s"] / b["prefill_s"] - 1), 1),
            tpot_change_pct=None if not b["tpot_s"] else round(100 * (o["tpot_s"] / b["tpot_s"] - 1), 1),
            bytes_change_pct=round(100 * (o["total_bytes_read"] / max(b["total_bytes_read"], 1) - 1), 2))
    return out


def table(summ, whole):
    scope = "whole model" if whole else "layer slice"
    lines = [f"| config | prefill s ({scope}) | prefill tok/s | TPOT s | decode tok/s | TTFT s | peak RAM MB | "
             "bytes read GB | read MB/s (decode) | CPU util (decode) | expert wait s (decode) | identical | "
             "vs baseline (prefill / TPOT / bytes) |", "|" + "---|" * 13]
    for c, o in summ.items():
        d1 = o["phases"].get("decode1", o["phases"]["prefill"])
        vs = next((v for k, v in o.items() if k.startswith("vs_")), None)
        lines.append("| %s | %.2f | %.4f | %s | %s | %s | %d | %.2f | %.1f | %.2f | %.2f | %s | %s |" % (
            c, o["prefill_s"], o["prefill_tok_per_s"], o["tpot_s"], o["decode_tok_per_s"], o["ttft_s"],
            o["peak_rss_mb"], o["total_bytes_read"] / 1e9, d1["read_MBps"]["mean"], d1["cpu_util"]["mean"],
            d1["expert_wait_s"]["mean"], "yes" if o["identical_to_baseline"] else "NO",
            "baseline" if vs is None else f"{vs['prefill_change_pct']:+.1f} % / {vs['tpot_change_pct']:+.1f} % / "
                                          f"{vs['bytes_change_pct']:+.2f} %"))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/kimi_k31/gen_paris.json")
    ap.add_argument("--configs", default="blocking,s19,s19_admit")
    ap.add_argument("--layers", type=int, default=4, help="0 = whole model")
    ap.add_argument("--decode", type=int, default=2)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--resident-gb", type=float, default=0.0)
    ap.add_argument("--name", default="s15")
    ap.add_argument("--worker", default=None)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.worker:
        return worker(a)
    cfgs = a.configs.split(",")
    for c in cfgs:
        assert c in CONFIGS, c
    od = "results/bench"
    os.makedirs(od, exist_ok=True)
    runs = []
    for r in range(a.rounds):
        order = cfgs if r % 2 == 0 else cfgs[::-1]
        for c in order:
            tmp = os.path.join(od, f".{a.name}_{c}_{r}.json")
            cmd = [sys.executable, os.path.abspath(__file__), "--worker", c, "--out", tmp, "--ref", a.ref,
                   "--layers", str(a.layers), "--decode", str(a.decode), "--resident-gb", str(a.resident_gb)]
            rc = subprocess.call(cmd)
            if rc != 0:
                print("FAILED", c, r, "rc", rc, flush=True)
                runs.append(dict(config=c, round=r, failed=True, rc=rc))
                continue
            x = json.load(open(tmp))
            os.remove(tmp)
            x["round"] = r
            runs.append(x)
    ok = [x for x in runs if not x.get("failed")]
    base = next(x for x in ok if x["config"] == cfgs[0])
    ref = json.load(open(a.ref))
    summ = summarise(ok, [p["out_sha256"] for p in base["phases"]], a.layers == 0, len(ref["prompt_ids"]))
    res = dict(label="CPU (4-core container; real Kimi K3.1 weights over the network, not an SSD); S15 fixed protocol",
               protocol=dict(ref=a.ref, prompt_ids=ref["prompt_ids"], decode_tokens=ref["generated_ids"][:a.decode],
                             layers=a.layers or "all", rounds=a.rounds, resident_gb=a.resident_gb,
                             executor="vz_kimi_pack.KimiPacked q8 keep 8", order="alternating per round",
                             process="one process per configuration and round"),
               failed_runs=[x for x in runs if x.get("failed")], summary=summ, runs=ok,
               not_measurable_here=dict(energy="no RAPL counter in this container",
                                        gpu="no GPU; reference protocol docs/VOID_ZERO_GPU_COMPARISON.md",
                                        ssd="weights read over the network from the hub, not from an SSD"))
    json.dump(res, open(os.path.join(od, f"kimi_bench_{a.name}.json"), "w"), indent=1)
    md = table(summ, a.layers == 0)
    open(os.path.join(od, f"kimi_bench_{a.name}.md"), "w").write(
        f"# Kimi benchmark `{a.name}` (CPU; {res['protocol']['layers']} layers; {a.rounds} rounds)\n\n" + md + "\n")
    print(md)
    return 0 if not res["failed_runs"] else 1


if __name__ == "__main__":
    sys.exit(main() or 0)
