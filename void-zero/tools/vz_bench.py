#!/usr/bin/env python3
"""VOID ZERO — unified, fair benchmark framework (master directive §11).

One schema for every backend, one label per number, and a comparison guard that refuses unfair claims.

    python3 tools/vz_bench.py run --model qwen --out results/bench/qwen_cpu.json [--threads 1 2 4] [--runs 3]
    python3 tools/vz_bench.py compare A.json B.json            # prints what may / may not be concluded

BACKENDS (every record carries backend + label):
  cpu     MEASURED: the VOID runtime (VZX program compiled from lang/*.void) on this machine's CPU, wall clock.
  sim     SIMULATED: the phase-11 / S2 architecture simulator replaying a real execution trace
          (results/s2/sim_programs_s2.json); never presented as a measurement.
  fpga    BLOCKED unless a real board is attached (VZ_BK_FPGA with a non-mock device); the MOCK device is a software model.
  nvidia  delegated to tools/vz_nvidia_bench.py (7-step preflight); BLOCKED without a GPU, a CUDA build and offload.
METRICS (unit; how):
  tokens_per_s           tok/s    decode, batch 1, greedy, median of runs
  ttft_s                 s        prefill of the prompt + first token logits
  inter_token_latency_s  s        median decode step
  throughput_tok_s       tok/s    total generated tokens / wall time of the whole generation (prefill included)
  memory_bandwidth_GBps  GB/s     effective: weight bytes the engine reports reading per decode token / step time
  memory_utilization_GB  GB       peak RSS (VmHWM) of the worker process
  power_w, joules_per_token, perf_per_watt   BLOCKED unless an energy counter exists (RAPL powercap / board sensor);
                                  never estimated from TDP
  model_accuracy_ppl     -        perplexity on the fixed eval token file (first 256 tokens, 2 windows of 128)
  scaling_efficiency     -        tok/s(t threads) / (t * tok/s(1 thread)), per thread count
FAIRNESS RULES enforced by `compare`:
  * MEASURED vs SIMULATED / BLOCKED -> no performance conclusion.
  * Different model file or precision -> no conclusion without the accuracy numbers next to it.
  * A CPU measurement of the VOID runtime says nothing about VOID hardware: claims about VOID hardware need backend
    fpga/asic MEASURED; claims about an unfabricated ASIC are never supported by FPGA or CPU numbers.
  * A difference smaller than the run-to-run spread (vz_repro.compare) is "not significant".
"""
import argparse
import json
import os
import resource
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

MODELS = {  # name: (lang program, entry, vzm, prompt tokens, perplexity tokens)
    "qwen": ("qwen2", None, "/home/user/models/vzm/qwen2.5-0.5b-q4mix.vzm", "/home/user/models/data/qwen_eval.npy",
             "/home/user/models/data/qwen_ppl1024.npy"),
    "olmoe": ("olmoe", "olmoe", "/home/user/models/vzm/olmoe-1b-7b-q4aw.vzm", "/home/user/models/data/olmoe_en_wiki_eval.npy",
              "/home/user/models/data/olmoe_ppl1024.npy"),
}
PPL_WINDOWS = (0, 128)   # two 128-token windows of the perplexity file
SIM_FILE = os.path.join(ROOT, "results", "s2", "sim_programs_s2.json")
SIM_NAME = {"qwen": "qwen2", "olmoe": "olmoe"}
METRICS = ["tokens_per_s", "ttft_s", "inter_token_latency_s", "throughput_tok_s", "memory_bandwidth_GBps",
           "memory_utilization_GB", "power_w", "joules_per_token", "perf_per_watt", "model_accuracy_ppl",
           "scaling_efficiency"]


def energy_counter():
    for p in ("/sys/class/powercap/intel-rapl:0/energy_uj", "/sys/class/powercap/intel-rapl/intel-rapl:0/energy_uj"):
        if os.path.exists(p) and os.access(p, os.R_OK):
            return p
    return None


def _nll(lg, tg):
    lg = lg.astype(np.float64)
    mx = lg.max(1, keepdims=True)
    return float((np.log(np.exp(lg - mx).sum(1)) + mx[:, 0] - lg[np.arange(len(tg)), tg]).sum())


def worker(model, prompt_len, gen, runs):
    """runs in a subprocess (thread count fixed by OMP_NUM_THREADS before the library loads)"""
    import vz_lib
    from voidc.voidc import compile_source
    lang, entry, vzm, data, ppl_data = MODELS[model]
    vzx = os.path.join(tempfile.mkdtemp(prefix="bench_"), "p.vzx")
    compile_source(open(os.path.join(ROOT, "lang", lang + ".void")).read(), vzx, model_override=vzm,
                   **(dict(entry=entry) if entry else {}))
    ids = np.load(data).tolist()
    S = prompt_len + gen + 8
    m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=max(S, 136))
    rt = vz_lib.Runtime(vzx, m, max_t=128, max_seq=max(S, 136))
    ec = energy_counter()
    res = []
    for r in range(runs + 1):                      # run 0 = warm-up, reported separately
        prompt = ids[r * 7:r * 7 + prompt_len]
        if len(prompt) != prompt_len:
            raise ValueError(f"prompt {r} has {len(prompt)} tokens, need {prompt_len}")
        e0 = int(open(ec).read()) if ec else None
        t0 = time.perf_counter()
        lg = rt.run(prompt, pos=0)[0]
        ttft = time.perf_counter() - t0
        steps, b_dec = [], 0.0
        for i in range(gen):
            t = int(np.argmax(lg))
            m.reset_stats()
            s0 = time.perf_counter()
            lg = rt.run([t], pos=prompt_len + i)[0]
            steps.append(time.perf_counter() - s0)
            st = m.stats()
            b_dec += st["bytes_read"] + st["dense_bytes_read"] + st["expert_bytes_read"]
        wall = time.perf_counter() - t0
        e1 = int(open(ec).read()) if ec else None
        res.append(dict(ttft_s=ttft, step_s=steps, wall_s=wall, bytes_per_token=b_dec / gen,
                        energy_j=(e1 - e0) / 1e6 if ec else None))
    nll, n = 0.0, 0
    pids = np.load(ppl_data).tolist()
    for s in PPL_WINDOWS:
        w = pids[s:s + 128]
        if len(w) != 128:
            raise ValueError(f"perplexity window at {s} has {len(w)} tokens (file {ppl_data} too short)")
        nll += _nll(rt.run(w, pos=0, out_all=True)[:-1], np.array(w[1:]))
        n += 127
    rt.close()
    m.close()
    return dict(runs=res, ppl=float(np.exp(nll / n)), vmhwm_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                weight_file_bytes=os.path.getsize(vzm))


def summarize(w, gen):
    import vz_repro
    runs = w["runs"][1:]
    itl = [float(np.median(r["step_s"])) for r in runs]
    tps = [1.0 / x for x in itl]
    out = dict(
        tokens_per_s=vz_repro.stats(tps), ttft_s=vz_repro.stats([r["ttft_s"] for r in runs]),
        inter_token_latency_s=vz_repro.stats(itl),
        throughput_tok_s=vz_repro.stats([gen / r["wall_s"] for r in runs]),
        memory_utilization_GB=w["vmhwm_kb"] / 1e6, model_accuracy_ppl=w["ppl"], warmup_run=w["runs"][0]["wall_s"])
    bpt = float(np.median([r["bytes_per_token"] for r in runs]))
    out["memory_bandwidth_GBps"] = (bpt * float(np.median(tps)) / 1e9 if bpt > 0 else
                                    dict(status="NOT_REPORTED", reason="engine reported 0 bytes read in RAM mode; "
                                         "weights are resident, the counter covers storage reads only"))
    if runs[0]["energy_j"] is not None:
        j = float(np.median([r["energy_j"] / (gen) for r in runs]))
        out.update(joules_per_token=j, power_w=float(np.median([r["energy_j"] / r["wall_s"] for r in runs])),
                   perf_per_watt=float(np.median(tps)) / float(np.median([r["energy_j"] / r["wall_s"] for r in runs])))
    else:
        for k in ("power_w", "joules_per_token", "perf_per_watt"):
            out[k] = dict(status="BLOCKED", reason="no readable energy counter (RAPL powercap absent in this VM); "
                                                  "not estimated from TDP")
    return out


def run(a):
    import vz_repro
    rec = dict(backend="cpu", label="MEASURED: VOID runtime on this machine's CPU — not VOID hardware", model=a.model,
               vzm=MODELS[a.model][2], prompt_len=a.prompt_len, gen=a.gen, runs=a.runs, by_threads={})
    for t in a.threads:
        env = dict(os.environ, OMP_NUM_THREADS=str(t))
        p = subprocess.run([sys.executable, __file__, "_worker", a.model, str(a.prompt_len), str(a.gen), str(a.runs)],
                           env=env, capture_output=True, text=True, timeout=7200)
        line = next((ln for ln in p.stdout.splitlines() if ln.startswith("@@")), None)
        if not line:
            rec["by_threads"][str(t)] = dict(status="FAIL", stderr=p.stderr[-1500:])
            continue
        rec["by_threads"][str(t)] = summarize(json.loads(line[2:]), a.gen)
    ok = {int(k): v for k, v in rec["by_threads"].items() if "tokens_per_s" in v}
    if 1 in ok:
        base = ok[1]["tokens_per_s"]["median"]
        rec["scaling_efficiency"] = {str(t): v["tokens_per_s"]["median"] / (t * base) for t, v in sorted(ok.items())}
    else:
        rec["scaling_efficiency"] = dict(status="NOT_MEASURED", reason="1-thread run missing")
    rec["manifest"] = vz_repro.manifest(models=[MODELS[a.model][2]], datasets=list(MODELS[a.model][3:5]))
    # the other backends, recorded with their real status (never filled with numbers)
    sim = {}
    if os.path.exists(SIM_FILE):
        p = json.load(open(SIM_FILE))["programs"].get(SIM_NAME[a.model], {}).get("simulated", {})
        for preset, v in p.items():
            sim[preset] = dict(label="SIMULATED — not measured hardware",
                               simulated_tokens_per_s=v["decode"].get("simulated_tokens_per_s"),
                               note="trace of the Q4 (not Q4-AW) VZM; see results/s2/sim_programs_s2.json")
    rec["other_backends"] = dict(
        sim=sim or dict(status="NOT_AVAILABLE"),
        fpga=dict(status="BLOCKED", reason="no FPGA board / vendor tools (B1); the MOCK device is a software model"),
        nvidia=dict(status="BLOCKED", reason="no NVIDIA GPU (B4): run tools/vz_nvidia_bench.py on a GPU host"))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fh:
        json.dump(rec, fh, indent=1)
    for t, v in rec["by_threads"].items():
        if "tokens_per_s" in v:
            print(f"{a.model} threads={t}: {v['tokens_per_s']['median']:.2f} tok/s, TTFT {v['ttft_s']['median']:.3f} s, "
                  f"ppl {v['model_accuracy_ppl']:.2f}, RSS {v['memory_utilization_GB']:.2f} GB")
        else:
            print(f"{a.model} threads={t}: {v.get('status')}")
    return 0


def comparable(a, b):
    """-> dict(performance=bool, void_hardware_claim=bool, reasons=[...]).
    performance: a speed comparison of the two records is meaningful (both MEASURED, same model file).
    void_hardware_claim: the comparison may say something about VOID hardware (a MEASURED fpga record is involved;
    an ASIC record can never be MEASURED here)."""
    reasons = []
    la, lb = a.get("label", ""), b.get("label", "")
    measured = la.startswith("MEASURED") and lb.startswith("MEASURED")
    if not measured:
        reasons.append(f"only MEASURED records can be compared for performance (got {la[:30]!r} vs {lb[:30]!r})")
    same = a.get("vzm") == b.get("vzm")
    if not same:
        reasons.append("different model files / precisions: report accuracy (ppl) next to speed, no speed-only claim")
    backends = {a.get("backend"), b.get("backend")}
    hw = measured and "fpga" in backends
    if not hw:
        reasons.append("no MEASURED VOID hardware record: no statement about VOID hardware (vs NVIDIA or anything)")
    if "asic" in backends:
        hw = False
        reasons.append("no ASIC exists: ASIC numbers can only be SIMULATED")
    return dict(performance=measured and same, void_hardware_claim=hw, reasons=reasons)


def compare(pa, pb):
    a, b = json.load(open(pa)), json.load(open(pb))
    c = comparable(a, b)
    print("performance comparison meaningful:", c["performance"])
    print("statement about VOID hardware allowed:", c["void_hardware_claim"])
    for r in c["reasons"]:
        print(" -", r)
    return 0


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "_worker":
        sys.path.insert(0, HERE)
        r = worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]))
        print("@@" + json.dumps(r))
        return 0
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--model", choices=sorted(MODELS), required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--threads", type=int, nargs="+", default=[1, 2, 4])
    r.add_argument("--runs", type=int, default=3)
    r.add_argument("--prompt-len", type=int, default=64)
    r.add_argument("--gen", type=int, default=32)
    c = sub.add_parser("compare")
    c.add_argument("a")
    c.add_argument("b")
    a = ap.parse_args()
    return run(a) if a.cmd == "run" else compare(a.a, a.b)


if __name__ == "__main__":
    sys.exit(main())
