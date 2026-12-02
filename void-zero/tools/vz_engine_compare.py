#!/usr/bin/env python3
"""VOID ZERO — fair engine comparison (phase 8, part H). One engine per process, same machine, same token ids.

    python3 tools/vz_engine_compare.py --engine void_ram|void_stream|llamacpp --budget-mb 0|1024|... --out run.json

Unified:
  model       : OLMoE-1B-7B-0924 (same weights; VOID ZERO = our Q4G64 conversion with Q8 embedding/head,
                llama.cpp = the official allenai GGUF q4_0). The quantisations DIFFER (stated in every result).
  tokens      : identical token ids (WikiText-2 test, OLMoE tokenizer) fed directly to both engines
  prompt      : 128 tokens prefill, then 64 greedy decode steps
  perplexity  : 1024 tokens, non-overlapping 128-token windows (same as phase 7B)
  threads     : 4 (all cores)
  memory      : --budget-mb 0 = no limit (RAM-resident); otherwise the process enters a cgroup-v1 limit first
                (VOID ZERO: residency planner in stream mode; llama.cpp: mmap, the kernel page cache streams
                the file from storage under the same limit)
Measured: TTFT/prefill tok/s, decode tok/s, peak RSS (VmHWM), cgroup peak, bytes read from storage
(/proc/self/io read_bytes: real block-device reads, page cache hits excluded), perplexity, greedy tokens.
No GPU exists in this environment: GPU columns are recorded as "not tested".
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DATA = "/home/user/models/data"


def io_read_bytes():
    for line in open("/proc/self/io"):
        if line.startswith("read_bytes:"):
            return int(line.split()[1])
    return 0


def vm_hwm_mb():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--engine", choices=["void_ram", "void_stream", "llamacpp"], required=True)
    ap.add_argument("--budget-mb", type=int, default=0)
    ap.add_argument("--vzm", default="/home/user/models/vzm/olmoe-1b-7b-q4.vzm")
    ap.add_argument("--gguf", default="/home/user/models/gguf/olmoe-1b-7b-0924-q4_0.gguf")
    ap.add_argument("--calib", default="results/phase8/step3/calibration_mixed.json")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.budget_mb:
        import vz_budget
        vz_budget.CG = "/sys/fs/cgroup/memory/vz_compare"
        vz_budget.enter_cgroup(a.budget_mb)
    import numpy as np
    prompt = np.load(os.path.join(DATA, "olmoe_en_wiki_eval.npy"))[:128].tolist()
    ppl_ids = np.load(os.path.join(DATA, "olmoe_ppl1024.npy")).tolist()
    res = dict(engine=a.engine, budget_mb=a.budget_mb, threads=a.threads, gpu="not tested (no GPU in this environment)",
               quantisation="VOID ZERO Q4G64 (asym, group 64) + Q8 embedding/head" if a.engine != "llamacpp" else "llama.cpp q4_0 (symmetric, group 32), official allenai GGUF")
    io0 = io_read_bytes()
    t_load = time.perf_counter()
    if a.engine == "llamacpp":
        os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
        from llama_cpp import Llama
        import llama_cpp
        res["engine_version"] = f"llama-cpp-python {llama_cpp.__version__}"
        llm = Llama(model_path=a.gguf, n_ctx=256, n_threads=a.threads, n_threads_batch=a.threads, logits_all=True,
                    use_mmap=True, verbose=False, n_batch=128)

        def reset():
            llm.reset()

        def fwd(toks, all_logits=False):
            llm.eval(toks)
            sc = np.array(llm.scores[: llm.n_tokens], dtype=np.float32)
            return sc[-len(toks):] if all_logits else sc[-1]
    else:
        import vz_lib
        res["engine_version"] = "VOID ZERO libvoidzero (this repository)"
        if a.engine == "void_ram":
            m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_RAM, max_seq=256)
        else:
            import vz_planner, vz_budget
            from vz_planner import sizes_from_vzm
            cal = json.load(open(a.calib))
            trace = np.load(a.calib.replace(".json", ".trace.npz"))["trace"]
            m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_STREAM, max_seq=256, io_threads=4, ring=3, lazy=True)
            sz = sizes_from_vzm(a.vzm, ctx=256)
            used = vz_budget.cg("memory.usage_in_bytes") if a.budget_mb else 64 << 20
            budget = (a.budget_mb or 6144) << 20
            p = vz_planner.plan(budget, used, sz["dense"], sz["expert"], sz["embd"], sz["head"], sz["ring"], sz["kv"],
                                sz["scratch"], trace, cal["t_batch"], sz["n_experts"])
            m.set_plan(p["dense_resident"], p["expert_slots"], p["embd_resident"])
            m.preload()
        pos = [0]

        def reset():
            pos[0] = 0

        def fwd(toks, all_logits=False):
            out = m.forward(toks, pos[0], all_logits=all_logits)
            pos[0] += len(toks)
            return out
    res["load_s"] = time.perf_counter() - t_load
    # prompt + greedy decode
    reset()
    t0 = time.perf_counter()
    lg = fwd(prompt)
    res["ttft_s"] = time.perf_counter() - t0
    res["prefill_tok_s"] = len(prompt) / res["ttft_s"]
    gen, t1 = [], time.perf_counter()
    for _ in range(64):
        t = int(np.argmax(lg))
        gen.append(t)
        lg = fwd([t])
    res["decode_tok_s"] = 64 / (time.perf_counter() - t1)
    res["greedy"] = gen
    # perplexity
    nll, n, t2 = 0.0, 0, time.perf_counter()
    for s in range(0, len(ppl_ids) - 127, 128):
        w = ppl_ids[s:s + 128]
        reset()
        out = fwd(w, all_logits=True)
        for i in range(127):
            row = out[i].astype(np.float64)
            mx = row.max()
            nll += float(np.log(np.exp(row - mx).sum()) + mx - row[w[i + 1]])
            n += 1
    res["ppl"] = float(np.exp(nll / n))
    res["ppl_s"] = time.perf_counter() - t2
    res["storage_read_bytes"] = io_read_bytes() - io0
    res["peak_rss_mb"] = vm_hwm_mb()
    if a.budget_mb:
        import vz_budget
        res["cgroup_max_mb"] = vz_budget.cg("memory.max_usage_in_bytes") / 2**20
    json.dump(res, open(a.out, "w"), indent=1)
    print(f"[{a.engine} {a.budget_mb or 'nolimit'}] load={res['load_s']:.1f}s prefill={res['prefill_tok_s']:.1f} t/s "
          f"decode={res['decode_tok_s']:.2f} t/s ppl={res['ppl']:.3f} rss_peak={res['peak_rss_mb']:.0f}MB "
          f"disk_read={res['storage_read_bytes'] / 1e9:.2f}GB" + (f" cg_max={res['cgroup_max_mb']:.0f}MB" if a.budget_mb else ""))


if __name__ == "__main__":
    main()
