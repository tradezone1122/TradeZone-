#!/usr/bin/env python3
"""VOID ZERO phase 9 M7 benchmarks (reproducible; every number below is measured on this machine).

    python3 tools/vz_phase9_bench.py model --rounds 3 --out results/phase9/m7/model.json
    python3 tools/vz_phase9_bench.py ops --out results/phase9/m7/ops.json

model: the existing engine (vz_llm RAM mode, expert-parallel off = phase 8 / on = phase 8.1) against the same
       model written in VOID LANG and executed by the VOID ISA runtime (CPU serial / CPU expert-parallel / NDP
       backend = EMULATED near-data device). One process per configuration (clean peak RSS), configurations
       interleaved over rounds. Same token ids: 128-token prompt (TTFT, prefill tok/s), 64 greedy decode steps,
       perplexity on 1024 WikiText-2 tokens (8 windows of 128). Correctness: greedy tokens and perplexity
       compared with the engine.
ops:   each VOID ISA instruction timed in isolation (a program repeating it), with the bytes it must move and the
       multiply-accumulates it performs, classified against this machine's measured limits
       (DRAM read bandwidth and the kernels' measured peak) as memory-bound, compute-bound or latency/overhead-bound.
GPU comparison: PENDING (no GPU in this environment).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
VZM = "/home/user/models/vzm/olmoe-1b-7b-q4.vzm"
DATA = "/home/user/models/data"
VZX = os.path.join(ROOT, "build", "void", "olmoe.vzx")


def hwm_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    return 0.0


def one(cfg):
    import vz_lib
    prompt = np.load(f"{DATA}/olmoe_en_wiki_eval.npy")[:128].tolist()
    ppl_ids = np.load(f"{DATA}/olmoe_ppl1024.npy").tolist()
    m = vz_lib.Model(VZM, mode=vz_lib.MODE_RAM, max_seq=256)
    dev = rt = None
    if cfg.startswith("engine"):
        m.set_expert_parallel(cfg == "engine_81")

        def fwd(t, pos, all_=False):
            return m.forward(t, pos, all_logits=all_)
    else:
        rt = vz_lib.Runtime(VZX, m, max_t=128, max_seq=256)
        if cfg == "void_ndp":
            dev = vz_lib.NDP(VZM, units=8, max_t=128)
            rt.set_backend("ndp", dev, True)
        else:
            rt.set_backend("cpu", None, cfg == "void_par")

        def fwd(t, pos, all_=False):
            o = rt.run(t, pos=pos, out_all=all_)
            return o if all_ else o[0]
    fwd(prompt[:8], 0)                                     # warm-up
    t0 = time.perf_counter()
    lg = fwd(prompt, 0)
    ttft = time.perf_counter() - t0
    if rt:
        rt.reset_stats()
    gen, t1 = [], time.perf_counter()
    for i in range(64):
        t = int(np.argmax(lg))
        gen.append(t)
        lg = fwd([t], 128 + i)
    dec = time.perf_counter() - t1
    ops = None
    if rt:
        st = rt.stats()
        ops = {k: v / 64 * 1e3 for k, v in st["op_seconds"].items()}
        ops["_interpreter_overhead"] = (st["run_s"] - sum(st["op_seconds"].values())) / 64 * 1e3
    nll, n = 0.0, 0
    t2 = time.perf_counter()
    for s in range(0, len(ppl_ids) - 127, 128):
        w = ppl_ids[s:s + 128]
        out = fwd(w, 0, True).astype(np.float64)
        mx = out[:-1].max(1, keepdims=True)
        lse = np.log(np.exp(out[:-1] - mx).sum(1)) + mx[:, 0]
        nll += float((lse - out[np.arange(127), w[1:]]).sum())
        n += 127
    res = dict(config=cfg, ttft_s=ttft, prefill_tok_s=128 / ttft, decode_tok_s=64 / dec, decode_ms_per_token=dec / 64 * 1e3,
               ppl=float(np.exp(nll / n)), ppl_s=time.perf_counter() - t2, greedy=gen, peak_rss_mb=hwm_mb(),
               decode_ms_by_op=ops)
    if rt:
        st = rt.stats()
        res.update(runtime_register_mb=st["register_bytes"] / 2**20, runtime_kv_mb=st["kv_bytes"] / 2**20)
    if dev:
        d = dev.stats()
        res.update(device_rss_mb=d["device_rss_mb"], ndp_note="emulated device: separate process, same CPU and DRAM")
        dev.close()
    if rt:
        rt.close()
    m.close()
    return res


def model_bench(a):
    if not os.path.exists(VZX):
        from voidc.voidc import compile_source
        os.makedirs(os.path.dirname(VZX), exist_ok=True)
        compile_source(open(os.path.join(ROOT, "lang", "olmoe.void")).read(), VZX, entry="olmoe")
    runs = []
    for r in range(a.rounds):
        for cfg in a.configs:
            env = dict(os.environ, OMP_WAIT_POLICY="PASSIVE") if cfg == "void_ndp" else dict(os.environ)
            p = subprocess.run([sys.executable, __file__, "one", cfg], capture_output=True, text=True, env=env)
            if p.returncode:
                runs.append(dict(config=cfg, round=r, error=p.stderr[-1500:]))
                continue
            x = json.loads(p.stdout.strip().splitlines()[-1])
            x["round"] = r
            runs.append(x)
            print(f"[{r}] {cfg:12s} prefill {x['prefill_tok_s']:6.1f} tok/s  decode {x['decode_tok_s']:6.2f} tok/s  "
                  f"ppl {x['ppl']:.4f}  rss {x['peak_rss_mb']:.0f} MB", file=sys.stderr)
    json.dump(runs, open(a.out + ".raw.json", "w"), indent=1)          # raw first: never lose a run
    ref = next(x for x in runs if x["config"] == "engine_phase8" and "greedy" in x)
    ref_greedy, ref_ppl = list(ref["greedy"]), ref["ppl"]
    for x in runs:
        if "greedy" in x:
            x["greedy_identical_to_engine"] = x["greedy"] == ref_greedy
            x["ppl_identical_to_engine"] = x["ppl"] == ref_ppl
            del x["greedy"]
    json.dump(dict(model=os.path.basename(VZM), program=os.path.relpath(VZX, ROOT), gpu="PENDING (no GPU here)",
                   runs=runs), open(a.out, "w"), indent=1)


# ------------------------------------------------------------------------------------------------ ops
def ops_bench(a):
    import vz_lib
    from voidc import vzx
    m = vz_lib.Model(VZM, mode=vz_lib.MODE_RAM, max_seq=4200)
    tmp = tempfile.mkdtemp()
    membw = a.membw * 1e9
    peak = {"q4g64": a.peak_q4 * 1e9, "q8g64": a.peak_q4 * 1e9, "f32": a.peak_f32 * 1e9, "elem": a.peak_elem * 1e9}
    out = []

    def bench(name, build, T, pos=0, reps=50, bytes_=0, macs=0, kind="elem", inputs=None):
        p = vzx.Program(topk=8)
        regs = build(p)
        for _ in range(reps):
            regs["body"](p)
        p.ins("END")
        path = p.save(os.path.join(tmp, name.replace(" ", "_") + ".vzx"))
        rt = vz_lib.Runtime(path, m, max_t=max(T, 8), max_seq=4200)
        rt.set_backend("cpu", None, True)
        for r, arr in (inputs or {}).items():
            rt.set_input(regs[r], arr)
        rt.run(T=T, pos=pos)
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            rt.run(T=T, pos=pos)
            ts.append((time.perf_counter() - t0) / reps)
        rt.close()
        t = float(np.median(ts))
        t_mem, t_cmp = bytes_ / membw, macs / peak[kind]
        bound = "memory" if t_mem >= t_cmp else "compute"
        eff = max(t_mem, t_cmp) / t
        cls = bound + "-bound" if eff >= 0.33 else f"latency/overhead-bound (roofline says {bound})"
        out.append(dict(op=name, T=T, pos=pos, us=t * 1e6, bytes=bytes_, macs=macs, roofline_mem_us=t_mem * 1e6,
                        roofline_compute_us=t_cmp * 1e6, efficiency=eff, classification=cls, sub_millisecond=t < 1e-3))
        print(f"{name:34s} T={T:<4d} {t * 1e6:9.1f} us  mem {t_mem * 1e6:8.1f}  cmp {t_cmp * 1e6:8.1f}  -> {cls}", file=sys.stderr)

    rng = np.random.default_rng(0)

    def qmv(wname, M, K, dt, nbytes, T):
        def build(p):
            x, y = p.reg("x", K), p.reg("y", M)
            w = p.weight(wname)
            return {"x": x, "body": lambda p: p.ins("QMV", (y, x), (w,))}
        bench(f"VQMV {wname} {dt} {M}x{K}", build, T, bytes_=nbytes + T * (K + M) * 4, macs=M * K * T, kind=dt,
              inputs={"x": rng.standard_normal((T, K)).astype(np.float32)})

    for T in (1, 16, 128):
        qmv("blk.0.wq", 2048, 2048, "q4g64", 2359296, T)
        qmv("blk.0.exp.0.w_gate", 1024, 2048, "q4g64", 1179648, T)
        qmv("blk.0.router", 64, 2048, "f32", 524288, T)
    qmv("lm_head", 50304, 2048, "q8g64", 109461504, 1)
    for T in (1, 128):
        def b_norm(p):
            x, y = p.reg("x", 2048), p.reg("y", 2048)
            w = p.weight("blk.0.attn_norm")
            return {"x": x, "body": lambda p: p.ins("NORM", (y, x), (w, 0, *vzx.Program.dbl(1e-5)))}
        bench("VNORM rms 2048", b_norm, T, bytes_=T * 2048 * 8, macs=T * 2048 * 3,
              inputs={"x": rng.standard_normal((T, 2048)).astype(np.float32)})

        def b_rope(p):
            x = p.reg("x", 2048)
            return {"x": x, "body": lambda p: p.ins("ROPE", (x,), (16, 128, *vzx.Program.dbl(10000.0)))}
        bench("VROPE 16x128", b_rope, T, bytes_=T * 2048 * 8, macs=T * 2048 * 3)

        def b_map(p):
            a_, b_ = p.reg("a", 1024), p.reg("b", 1024)
            return {"x": a_, "body": lambda p: p.ins("MAP", (b_, a_, b_), (vzx.MAP_FN["silu_mul"],))}
        bench("VMAP silu_mul 1024", b_map, T, bytes_=T * 1024 * 12, macs=T * 1024 * 4)
    for ctx in (128, 1024, 4096):
        def b_att(p):
            q, k, o = p.reg("q", 2048), p.reg("k", 2048), p.reg("o", 2048)
            p.ins("KVW", (vzx.NONE, k, k), (0,))
            return {"x": q, "body": lambda p: p.ins("ATT", (o, q), (0, 16, 16, 128))}
        bench(f"VATT context {ctx}", b_att, 1, pos=ctx - 1, bytes_=2 * ctx * 2048 * 4, macs=2 * ctx * 2048, kind="f32")
    for T in (1, 16):
        def b_route(p):
            lg, ids, w = p.reg("lg", 64), p.reg("ids", 8, dtype=vzx.I32), p.reg("w", 8)
            return {"x": lg, "body": lambda p: p.ins("ROUTE", (ids, w, lg), (8, 0))}
        bench("VROUTE softmax+top8 of 64", b_route, T, bytes_=T * 64 * 4, macs=T * 64 * 8,
              inputs={"x": rng.standard_normal((T, 64)).astype(np.float32)})
    for T in (1, 16):
        def b_dsp(p):
            x, lg = p.reg("x", 2048), p.reg("lg", 64)
            ids, w, y = p.reg("ids", 8, dtype=vzx.I32), p.reg("w", 8), p.reg("y", 2048)
            xe, g, u = (p.reg(n, c, rows=vzx.ROWS_N) for n, c in (("xe", 2048), ("g", 1024), ("u", 1024)))
            es = p.expert_set("blk.0.exp.%d.", ["w_gate", "w_up", "w_down"], 0)
            p.ins("QMV", (lg, x), (p.weight("blk.0.router"),))
            p.ins("ROUTE", (ids, w, lg), (8, 0))
            return {"x": x, "es": es, "regs": (x, ids, w, y, xe, g, u), "body": lambda p: p.ins("DSP", (y, x, ids, w, xe, xe), (es, 0, 0, 1))}
        # DSP needs its region after END: build manually
        p = vzx.Program(topk=8)
        regs = b_dsp(p)
        x, ids, w, y, xe, g, u = regs["regs"]
        reps = 20
        for _ in range(reps):
            p.ins("DSP", (y, x, ids, w, xe, xe), (regs["es"], 0, 4, 1))
        p.ins("END")
        start = len(p.insts)
        p.ins("QMV", (g, xe), (vzx.Program.expert_w(regs["es"], 0),))
        p.ins("QMV", (u, xe), (vzx.Program.expert_w(regs["es"], 1),))
        p.ins("MAP", (u, g, u), (vzx.MAP_FN["silu_mul"],))
        p.ins("QMV", (xe, u), (vzx.Program.expert_w(regs["es"], 2),))
        for i in range(2, 2 + reps):
            op, fl, o, im = p.insts[i]
            p.insts[i] = (op, fl, o, [im[0], start, 4, im[3]])
        path = p.save(os.path.join(tmp, f"dsp{T}.vzx"))
        rt = vz_lib.Runtime(path, m, max_t=16, max_seq=16)
        rt.set_backend("cpu", None, True)
        rt.set_input(x, rng.standard_normal((T, 2048)).astype(np.float32))
        rt.run(T=T)
        rt.reset_stats()
        ts = []
        for _ in range(5):
            t0 = time.perf_counter()
            rt.run(T=T)
            ts.append(time.perf_counter() - t0)
        st = rt.stats()
        rt.close()
        ne = st["dispatched_experts"] / 5 / reps
        t = float(np.median(ts)) / reps
        bytes_ = ne * 3538944 + T * 2048 * 8
        macs = T * 8 * 3 * 2048 * 1024
        t_mem, t_cmp = bytes_ / membw, macs / peak["q4g64"]
        bound = "memory" if t_mem >= t_cmp else "compute"
        eff = max(t_mem, t_cmp) / t
        cls = bound + "-bound" if eff >= 0.33 else f"latency/overhead-bound (roofline says {bound})"
        out.append(dict(op=f"VDSP 8-of-64 SwiGLU experts (layer 0)", T=T, pos=0, us=t * 1e6, bytes=bytes_, macs=macs,
                        experts=ne, roofline_mem_us=t_mem * 1e6, roofline_compute_us=t_cmp * 1e6, efficiency=eff,
                        classification=cls, sub_millisecond=t < 1e-3))
        print(f"VDSP experts T={T} {t * 1e6:.1f} us ({ne:.1f} experts) -> {cls}", file=sys.stderr)
    json.dump(dict(limits=dict(dram_read_GBps=a.membw, q4_peak_GMACs=a.peak_q4, f32_peak_GMACs=a.peak_f32,
                               elementwise_peak_Gops=a.peak_elem,
                               source="results/phase8_1/step5/kernel_bench.jsonl (membw; hot T=64 kernels)"),
                   ops=out, gpu="PENDING"), open(a.out, "w"), indent=1)


def main():
    if len(sys.argv) > 2 and sys.argv[1] == "one":
        print(json.dumps(one(sys.argv[2])))
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["model", "ops"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--configs", nargs="+", default=["engine_phase8", "engine_81", "void_serial", "void_par", "void_ndp"])
    ap.add_argument("--membw", type=float, default=48.1)
    ap.add_argument("--peak-q4", type=float, default=99.0)
    ap.add_argument("--peak-f32", type=float, default=159.4)
    ap.add_argument("--peak-elem", type=float, default=20.0, help="rough scalar/elementwise op rate (G/s), 4 cores")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    (model_bench if a.what == "model" else ops_bench)(a)


if __name__ == "__main__":
    main()
