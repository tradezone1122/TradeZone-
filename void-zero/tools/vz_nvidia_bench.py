#!/usr/bin/env python3
"""VOID ZERO — NVIDIA GPU comparison harness (phase 13 hardening of the phase 14 methodology, docs/14 and
docs/PHASE13_GPU_BENCHMARK_HARNESS_REPORT.md).

    python3 tools/vz_nvidia_bench.py --out results/phase14/<host>.json [--models olmoe olmo qwen] [--runs 5]
    python3 tools/vz_nvidia_bench.py --preflight-only --out x.json

PREFLIGHT (every check recorded; any failure => status BLOCKED with the reason, and no number is produced):
  1 gpu_present        `nvidia-smi -L` lists at least one GPU
  2 driver_functional  `nvidia-smi --query-gpu=...` answers (name, memory, power limit, driver version)
  3 cuda_available     libcuda loads and cuInit(0) == 0; CUDA version reported by the driver
  4 llama_cuda_build   llama_cpp.llama_supports_gpu_offload() is True (a CPU build would silently run on the CPU)
  per model:
  5 model_file         GGUF present; sha256 recorded
  6 tokenizer_match    the GGUF tokenizer gives exactly the token ids of the HF tokenizer used to make the shared token
                       files on a fixed probe text (never compare different token sequences)
  7 gpu_offload        after loading with n_gpu_layers=-1, GPU memory used grows by >= 70% of the GGUF size; otherwise
                       the model did NOT run on the GPU and the result is BLOCKED (never reported as GPU execution)
MEASUREMENTS (only after all checks pass): cold run then warm runs; TTFT / prefill tok/s (128-token prompt), decode
tok/s (64 greedy steps), perplexity (1024 tokens, 8 windows), GPU memory, GPU utilisation and power sampled every
100 ms (energy = integral of power.draw; accelerator only), median / stdev / min / max; raw samples kept.
Precision disclosure: GGUF type vs VOID ZERO Q4G64 — different formats, reported with perplexity.
"""
import argparse
import ctypes
import hashlib
import json
import os
import platform
import shutil
import statistics as S
import subprocess
import sys
import threading
import time

DATA = "/home/user/models/data"
PROBE_TEXT = "The quick brown fox jumps over the lazy dog. def f(x): return x**2  # 123"
MODELS = {   # name: (gguf, HF tokenizer dir, token file, perplexity file, VOID ZERO format for the disclosure)
    "olmoe": ("/home/user/models/gguf/olmoe-1b-7b-0924-q4_0.gguf", "/home/user/models/OLMoE-1B-7B", "olmoe_en_wiki_eval.npy",
              "olmoe_ppl1024.npy", "VOID ZERO Q4G64 (asym, group 64) + Q8 embedding/head"),
    "olmo": ("/home/user/models/gguf/olmo-1b-0724-q4_0.gguf", "/home/user/models/OLMo-1B-0724", "olmoe_en_wiki_eval.npy",
             "olmoe_ppl1024.npy", "VOID ZERO q4mix (Q4G64 + some Q8)"),
    "qwen": ("/home/user/models/gguf/qwen2.5-0.5b-q4_0.gguf", "/home/user/models/Qwen2.5-0.5B", "qwen_eval.npy",
             "qwen_ppl1024.npy", "VOID ZERO Q4G64"),
}


def run(cmd, timeout=30):
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return p.returncode, p.stdout, p.stderr


def smi(query):
    rc, out, err = run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"])
    if rc or not out.strip():
        raise RuntimeError((err or out or "nvidia-smi failed").strip()[:300])
    return [x.strip() for x in out.strip().splitlines()[0].split(",")]


def check(name, ok, detail):
    return dict(check=name, ok=bool(ok), detail=detail)


def preflight_system():
    checks = []
    if not shutil.which("nvidia-smi"):
        checks.append(check("gpu_present", False, "nvidia-smi not found: no NVIDIA driver / GPU on this machine"))
        return checks, None
    try:
        rc, out, err = run(["nvidia-smi", "-L"])
        gpus = [l for l in out.splitlines() if l.startswith("GPU ")]
        checks.append(check("gpu_present", rc == 0 and gpus, gpus or (err or out).strip()[:300]))
    except Exception as e:                                          # noqa: BLE001
        checks.append(check("gpu_present", False, str(e)))
    if not checks[-1]["ok"]:
        return checks, None
    info = None
    try:
        f = "name,memory.total,memory.used,power.limit,driver_version,clocks.max.memory,pci.bus_id"
        info = dict(zip(f.split(","), smi(f)))
        _, banner, _ = run(["nvidia-smi"])
        info["cuda_version_driver"] = banner.split("CUDA Version:")[1].split()[0] if "CUDA Version:" in banner else None
        checks.append(check("driver_functional", True, info))
    except Exception as e:                                          # noqa: BLE001
        checks.append(check("driver_functional", False, str(e)))
        return checks, None
    try:
        cuda = ctypes.CDLL("libcuda.so.1")
        rc = cuda.cuInit(0)
        checks.append(check("cuda_available", rc == 0, f"cuInit returned {rc}"))
    except OSError as e:
        checks.append(check("cuda_available", False, f"libcuda.so.1 not loadable: {e}"))
    try:
        import llama_cpp
        gpu = bool(llama_cpp.llama_supports_gpu_offload())
        checks.append(check("llama_cuda_build", gpu, f"llama-cpp-python {llama_cpp.__version__}, supports_gpu_offload={gpu}"))
    except ImportError as e:
        checks.append(check("llama_cuda_build", False, f"llama-cpp-python not installed: {e}"))
    return checks, info


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def tokenizer_match(gguf, hf_dir):
    """GGUF tokenizer vs the HF tokenizer that produced the shared token files, on a fixed probe text"""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import vz_lib
    from llama_cpp import Llama
    llm = Llama(model_path=gguf, vocab_only=True, verbose=False)
    a = llm.tokenize(PROBE_TEXT.encode(), add_bos=False, special=False)
    e = vz_lib.load_tokenizer(hf_dir).encode(PROBE_TEXT)
    b = list(e.ids if hasattr(e, "ids") else e)
    return a == b, dict(gguf_ids=a[:24], hf_ids=b[:24])


def preflight_model(name):
    gguf, hf, tok, ppl, fmt = MODELS[name]
    checks = []
    if not os.path.exists(gguf):
        checks.append(check("model_file", False, f"{gguf} not present"))
        return checks
    checks.append(check("model_file", True, dict(path=gguf, size=os.path.getsize(gguf), sha256=sha256(gguf))))
    if not (os.path.isdir(hf) and os.path.exists(os.path.join(DATA, tok)) and os.path.exists(os.path.join(DATA, ppl))):
        checks.append(check("tokenizer_match", False, "HF tokenizer or shared token files missing"))
        return checks
    try:
        ok, detail = tokenizer_match(gguf, hf)
        checks.append(check("tokenizer_match", ok, detail))
    except Exception as e:                                          # noqa: BLE001
        checks.append(check("tokenizer_match", False, str(e)[:300]))
    return checks


class Sampler:
    def __init__(self, period=0.1):
        self.period, self.samples, self._stop = period, [], threading.Event()

    def __enter__(self):
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()
        return self

    def _run(self):
        while not self._stop.is_set():
            try:
                p, u, m = smi("power.draw,utilization.gpu,memory.used")
                self.samples.append((time.time(), float(p), float(u), float(m)))
            except Exception:                                       # noqa: BLE001
                pass
            time.sleep(self.period)

    def __exit__(self, *a):
        self._stop.set()
        self.t.join()

    def joules(self):
        s = self.samples
        return sum((s[i + 1][0] - s[i][0]) * (s[i + 1][1] + s[i][1]) / 2 for i in range(len(s) - 1))


def measure(name, cold):
    import numpy as np
    from llama_cpp import Llama
    gguf, hf, tok, pplf, fmt = MODELS[name]
    mem0 = float(smi("memory.used")[0])
    t0 = time.perf_counter()
    llm = Llama(model_path=gguf, n_ctx=512, n_gpu_layers=-1, logits_all=True, verbose=False, n_batch=128)
    r = dict(cold=cold, load_s=time.perf_counter() - t0)
    mem1 = float(smi("memory.used")[0])
    r["gpu_mem_used_delta_mib"] = mem1 - mem0
    need = 0.7 * os.path.getsize(gguf) / 2**20
    r["gpu_offload_verified"] = r["gpu_mem_used_delta_mib"] >= need
    if not r["gpu_offload_verified"]:
        return r                                                    # NOT run on the GPU: no performance numbers
    prompt = np.load(os.path.join(DATA, tok))[:128].tolist()
    with Sampler() as s1:
        t = time.perf_counter()
        llm.eval(prompt)
        r["ttft_s"] = time.perf_counter() - t
    gen = []
    with Sampler() as s2:
        t = time.perf_counter()
        for _ in range(64):
            nx = int(np.argmax(llm.scores[llm.n_tokens - 1]))
            gen.append(nx)
            llm.eval([nx])
        r["decode_s"] = time.perf_counter() - t
    ids = np.load(os.path.join(DATA, pplf)).tolist()
    nll, n = 0.0, 0
    for st in range(0, len(ids) - 127, 128):
        w = ids[st:st + 128]
        llm.reset()
        llm.eval(w)
        sc = np.array(llm.scores[:128], dtype=np.float64)
        mx = sc[:-1].max(1, keepdims=True)
        nll += float((np.log(np.exp(sc[:-1] - mx).sum(1)) + mx[:, 0] - sc[np.arange(127), w[1:]]).sum())
        n += 127
    r.update(prefill_tok_s=128 / r["ttft_s"], decode_tok_s=64 / r["decode_s"], ppl=float(np.exp(nll / n)), greedy=gen,
             prefill_joules=s1.joules(), decode_joules=s2.joules(), joules_per_decode_token=s2.joules() / 64,
             gpu_util_mean_decode=S.mean([x[2] for x in s2.samples]) if s2.samples else None,
             gpu_mem_peak_mib=max([x[3] for x in s1.samples + s2.samples] or [mem1]),
             samples=dict(prefill=s1.samples, decode=s2.samples))
    return r


def stats(xs):
    return dict(median=S.median(xs), stdev=S.pstdev(xs), min=min(xs), max=max(xs), n=len(xs)) if xs else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=["olmoe", "olmo", "qwen"])
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--preflight-only", action="store_true")
    a = ap.parse_args()
    res = dict(tool="vz_nvidia_bench", host=platform.node(), cpu=platform.processor(), python=sys.version.split()[0],
               time=time.strftime("%Y-%m-%dT%H:%M:%S"), models={})
    sys_checks, info = preflight_system()
    res["preflight_system"] = sys_checks
    res["gpu"] = info
    failed = [c for c in sys_checks if not c["ok"]]
    if failed:
        res.update(status="BLOCKED", reason=f"{failed[0]['check']}: {failed[0]['detail']}")
    else:
        res["status"] = "READY" if a.preflight_only else "MEASURED"
    for name in a.models:
        mc = preflight_model(name)
        bad = [c for c in mc if not c["ok"]]
        entry = dict(preflight=mc, precision=dict(gpu="GGUF " + os.path.basename(MODELS[name][0]), void_zero=MODELS[name][4],
                                                  note="different 4-bit formats; compare with perplexity next to speed"))
        if failed:
            entry.update(status="BLOCKED", reason="system preflight failed")
        elif bad:
            entry.update(status="BLOCKED", reason=f"{bad[0]['check']}: {bad[0]['detail']}")
        elif a.preflight_only:
            entry["status"] = "READY"
        else:
            runs = [measure(name, cold=(i == 0)) for i in range(a.runs)]
            if not all(r["gpu_offload_verified"] for r in runs):
                entry.update(status="BLOCKED", reason="model did not run on the GPU (offload not verified)", raw=runs)
            else:
                warm = [r for r in runs if not r["cold"]] or runs
                entry.update(status="MEASURED", raw=runs, cold=runs[0],
                             warm=dict(decode_tok_s=stats([r["decode_tok_s"] for r in warm]),
                                       prefill_tok_s=stats([r["prefill_tok_s"] for r in warm]),
                                       ttft_s=stats([r["ttft_s"] for r in warm]),
                                       joules_per_decode_token=stats([r["joules_per_decode_token"] for r in warm])),
                             ppl=runs[0]["ppl"])
        res["models"][name] = entry
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, default=str)
    print(res["status"], res.get("reason", ""), {k: v["status"] for k, v in res["models"].items()})


if __name__ == "__main__":
    main()
