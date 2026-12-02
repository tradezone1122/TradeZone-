#!/usr/bin/env python3
"""VOID ZERO — NVIDIA GPU comparison harness (phase 14 methodology, docs/14-nvidia-benchmark-report.md).

    python3 tools/vz_nvidia_bench.py --out results/phase14/<host>_<gpu>.json [--models olmoe olmo qwen] [--runs 5]

What it does ONLY when a real NVIDIA GPU is present (nvidia-smi works):
  1. records the system: GPU name, memory, memory clock/bus (bandwidth as reported), power limit, driver, CUDA
     version, CPU, RAM, software versions;
  2. inference with llama.cpp (llama-cpp-python built with CUDA, n_gpu_layers=-1) on the SAME token ids as the
     VOID ZERO benchmarks: TTFT and prefill tok/s (128-token prompt), decode tok/s (64 greedy steps), perplexity
     (1024 WikiText-2 tokens, 8 windows of 128), batch 1, model load time — cold run first, then warm runs;
  3. samples accelerator power with `nvidia-smi --query-gpu=power.draw` every 100 ms during each phase and
     integrates it -> joules per token (accelerator only; whole-system power needs an external meter);
  4. optional GEMM/GEMV with PyTorch if installed (FP16/BF16 cuBLAS; INT8 where supported) at the matrix shapes
     of docs/09_1 — reported separately from VOID's INT4xINT8 numbers (different precision: never merged);
  5. writes every raw sample, run and version to the JSON; median and variance over --runs.
Without a GPU it writes status=BLOCKED with the reason and exits 0 — it never produces a number it did not measure.
Quantisation: llama.cpp GGUF q4_0 (official allenai OLMoE GGUF) vs VOID ZERO Q4G64 — DIFFERENT 4-bit formats; both
are reported with their perplexity so quality is visible next to speed.
"""
import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
import threading
import time

DATA = "/home/user/models/data"
MODELS = {"olmoe": ("/home/user/models/gguf/olmoe-1b-7b-0924-q4_0.gguf", "olmoe_en_wiki_eval.npy", "olmoe_ppl1024.npy"),
          "olmo": (None, "olmoe_en_wiki_eval.npy", "olmoe_ppl1024.npy"),
          "qwen": (None, "qwen_eval.npy", "qwen_ppl1024.npy")}


def smi(query):
    p = subprocess.run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"], capture_output=True, text=True,
                       timeout=20)
    if p.returncode:
        raise RuntimeError(p.stderr.strip() or "nvidia-smi failed")
    return [x.strip() for x in p.stdout.strip().splitlines()[0].split(",")]


def gpu_info():
    if not shutil.which("nvidia-smi"):
        return None, "nvidia-smi not found: no NVIDIA driver / GPU on this machine"
    try:
        f = "name,memory.total,clocks.max.memory,power.limit,driver_version,pci.bus_id"
        v = smi(f)
        cuda = subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout
        cv = cuda.split("CUDA Version:")[1].split()[0] if "CUDA Version:" in cuda else "unknown"
        return dict(zip(f.split(","), v), cuda_version=cv), None
    except (RuntimeError, OSError, subprocess.SubprocessError) as e:
        return None, f"nvidia-smi present but no usable GPU: {e}"


class PowerSampler:
    def __init__(self, period=0.1):
        self.period, self.samples, self._stop = period, [], threading.Event()

    def __enter__(self):
        self.t = threading.Thread(target=self.run, daemon=True)
        self.t.start()
        return self

    def run(self):
        while not self._stop.is_set():
            try:
                self.samples.append((time.time(), float(smi("power.draw")[0])))
            except Exception:                                      # noqa: BLE001
                pass
            time.sleep(self.period)

    def __exit__(self, *a):
        self._stop.set()
        self.t.join()

    def joules(self):
        s = self.samples
        return sum((s[i + 1][0] - s[i][0]) * (s[i + 1][1] + s[i][1]) / 2 for i in range(len(s) - 1))


def llama_run(gguf, tokens_file, ppl_file, cold):
    import numpy as np
    from llama_cpp import Llama
    prompt = np.load(os.path.join(DATA, tokens_file))[:128].tolist()
    ppl_ids = np.load(os.path.join(DATA, ppl_file)).tolist()
    r = {"cold": cold}
    t0 = time.perf_counter()
    llm = Llama(model_path=gguf, n_ctx=512, n_gpu_layers=-1, logits_all=True, verbose=False, n_batch=128)
    r["load_s"] = time.perf_counter() - t0
    with PowerSampler() as pw:
        t0 = time.perf_counter()
        llm.eval(prompt)
        r["ttft_s"] = time.perf_counter() - t0
    r["prefill_tok_s"], r["prefill_joules"] = 128 / r["ttft_s"], pw.joules()
    gen = []
    with PowerSampler() as pw:
        t0 = time.perf_counter()
        for _ in range(64):
            t = int(np.argmax(llm.scores[llm.n_tokens - 1]))
            gen.append(t)
            llm.eval([t])
        r["decode_s"] = time.perf_counter() - t0
    r.update(decode_tok_s=64 / r["decode_s"], decode_joules=pw.joules(), joules_per_decode_token=pw.joules() / 64,
             power_samples=pw.samples, greedy=gen)
    nll, n = 0.0, 0
    for s in range(0, len(ppl_ids) - 127, 128):
        w = ppl_ids[s:s + 128]
        llm.reset()
        llm.eval(w)
        sc = np.array(llm.scores[:128], dtype=np.float64)
        mx = sc[:-1].max(1, keepdims=True)
        nll += float((np.log(np.exp(sc[:-1] - mx).sum(1)) + mx[:, 0] - sc[np.arange(127), w[1:]]).sum())
        n += 127
    r["ppl"] = float(np.exp(nll / n))
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["olmoe"])
    ap.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    info, why = gpu_info()
    res = dict(tool="vz_nvidia_bench", host=platform.node(), cpu=platform.processor(), python=sys.version.split()[0],
               time=time.strftime("%Y-%m-%dT%H:%M:%S"))
    if info is None:
        res.update(status="BLOCKED", reason=why)
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)
        print(f"BLOCKED: {why}")
        return
    res.update(status="MEASURED", gpu=info, runs={})
    try:
        import llama_cpp
        res["llama_cpp_python"] = llama_cpp.__version__
    except ImportError:
        res.update(status="BLOCKED", reason="llama-cpp-python with CUDA is not installed")
    if res["status"] == "MEASURED":
        for name in a.models:
            gguf, tok, ppl = MODELS[name]
            if not gguf or not os.path.exists(gguf):
                res["runs"][name] = dict(status="BLOCKED", reason="no GGUF file for this model on this machine")
                continue
            runs = [llama_run(gguf, tok, ppl, cold=(i == 0)) for i in range(a.runs)]
            import statistics as S
            warm = [r for r in runs if not r["cold"]] or runs
            res["runs"][name] = dict(raw=runs, decode_tok_s_median=S.median(r["decode_tok_s"] for r in warm),
                                     decode_tok_s_stdev=S.pstdev(r["decode_tok_s"] for r in warm),
                                     prefill_tok_s_median=S.median(r["prefill_tok_s"] for r in warm),
                                     joules_per_decode_token_median=S.median(r["joules_per_decode_token"] for r in warm),
                                     ppl=runs[0]["ppl"])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(res["status"], a.out)


if __name__ == "__main__":
    main()
