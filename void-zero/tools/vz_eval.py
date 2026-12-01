#!/usr/bin/env python3
"""VOID ZERO — quality (perplexity) and performance measurement.

    ppl : python3 tools/vz_eval.py ppl  --hf <hf_dir> --vzm a.vzm ... [--torch] [--tokens 2048] [--ctx 512]
    perf: python3 tools/vz_eval.py perf --hf <hf_dir> --vzm a.vzm [--mode ram|stream] [--prompt-len 128] [--gen 64]

Perplexity: WikiText-2 (raw, test split) text joined with "\\n\\n", tokenised with the model's
tokenizer, first --tokens tokens, non-overlapping windows of --ctx tokens (each window starts with a
fresh KV cache). PPL = exp(mean NLL of every predicted token). The same windows are used for the
PyTorch reference (--torch) so the numbers are directly comparable.

Performance numbers are measured separately: TTFT/prefill, decode latency, storage bytes and I/O wait
(from the engine's own counters), process RSS (VmHWM), CPU time (getrusage).
"""
import argparse
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402

WIKI = "/home/user/models/data/wikitext2-test.parquet"


def wikitext_ids(tok, n, path):
    import pyarrow.parquet as pq
    text = "\n\n".join(pq.read_table(path).column("text").to_pylist())
    ids = tok.encode(text).ids
    if len(ids) < n:
        raise SystemExit("not enough tokens")
    return ids[:n]


def nll_sum(logits, targets):
    a = logits.astype(np.float64)
    mx = a.max(1, keepdims=True)
    lse = np.log(np.exp(a - mx).sum(1)) + mx[:, 0]
    return float((lse - a[np.arange(len(targets)), targets]).sum())


def ppl_vz(path, ids, ctx, mode="ram"):
    m = vz_lib.Model(path, mode=vz_lib.MODE_STREAM if mode == "stream" else vz_lib.MODE_RAM, max_seq=ctx)
    tot, n, t0 = 0.0, 0, time.time()
    for s in range(0, len(ids) - ctx + 1, ctx):
        w = ids[s:s + ctx]
        lg = m.forward(w, 0, all_logits=True)
        tot += nll_sum(lg[:-1], np.array(w[1:]))
        n += len(w) - 1
    m.close()
    return float(np.exp(tot / n)), n, time.time() - t0


def ppl_torch(hf, ids, ctx, threads=4):
    import torch
    from transformers import AutoModelForCausalLM
    torch.set_num_threads(threads)
    model = AutoModelForCausalLM.from_pretrained(hf, dtype=torch.float32, attn_implementation="eager").eval()
    tot, n, t0 = 0.0, 0, time.time()
    with torch.no_grad():
        for s in range(0, len(ids) - ctx + 1, ctx):
            w = ids[s:s + ctx]
            lg = model(torch.tensor([w]), use_cache=False).logits[0].float().numpy()
            tot += nll_sum(lg[:-1], np.array(w[1:]))
            n += len(w) - 1
    return float(np.exp(tot / n)), n, time.time() - t0


def cmd_ppl(a):
    tok = vz_lib.load_tokenizer(a.hf)
    ids = wikitext_ids(tok, a.tokens, a.wiki)
    res = {"dataset": "wikitext-2-raw-v1 test", "tokens": a.tokens, "ctx": a.ctx, "results": {}}
    if a.torch:
        p, n, dt = ppl_torch(a.hf, ids, a.ctx)
        res["results"]["torch-fp32"] = dict(ppl=p, predicted=n, seconds=dt)
        print(f"{'torch-fp32 (reference)':<34} ppl={p:8.4f}  ({n} predicted tokens, {dt:.1f}s)")
    for path in a.vzm:
        p, n, dt = ppl_vz(path, ids, a.ctx, a.mode)
        res["results"][os.path.basename(path)] = dict(ppl=p, predicted=n, seconds=dt, file_bytes=os.path.getsize(path))
        print(f"{os.path.basename(path):<34} ppl={p:8.4f}  ({n} predicted tokens, {dt:.1f}s, "
              f"file {os.path.getsize(path) / 1e6:.0f} MB)")
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


def cpu_s():
    r = resource.getrusage(resource.RUSAGE_SELF)
    return r.ru_utime + r.ru_stime


def cmd_perf(a):
    tok = vz_lib.load_tokenizer(a.hf)
    ids = wikitext_ids(tok, a.prompt_len, a.wiki)
    rss0 = vz_lib.rss_mb()[0]
    mode = vz_lib.MODE_STREAM if a.mode == "stream" else vz_lib.MODE_RAM
    t_open = time.perf_counter()
    m = vz_lib.Model(a.vzm, mode=mode, max_seq=a.prompt_len + a.gen + 8, io_threads=a.io_threads, ring=a.ring)
    t_open = time.perf_counter() - t_open
    st_open = m.stats()
    m.reset_stats()
    runs = []
    for rep in range(a.reps):
        c0, w0 = cpu_s(), time.perf_counter()
        m.reset_stats()
        t0 = time.perf_counter()
        logits = m.forward(ids, 0)
        ttft = time.perf_counter() - t0
        sp = m.stats()
        m.reset_stats()
        pos, nxt = len(ids), int(np.argmax(logits))
        lat = []
        for _ in range(a.gen):
            t1 = time.perf_counter()
            logits = m.forward([nxt], pos)
            lat.append(time.perf_counter() - t1)
            nxt, pos = int(np.argmax(logits)), pos + 1
        sd = m.stats()
        wall, cpu = time.perf_counter() - w0, cpu_s() - c0
        lat = np.array(lat)
        runs.append(dict(
            prefill_tokens=len(ids), ttft_s=ttft, prefill_tok_s=len(ids) / ttft,
            prefill_bytes_read=sp["bytes_read"], prefill_io_wait_s=sp["io_wait_s"], prefill_matmul_s=sp["matmul_s"],
            decode_tokens=a.gen, decode_tok_s=a.gen / lat.sum(), decode_ms_mean=lat.mean() * 1e3,
            decode_ms_p50=float(np.median(lat)) * 1e3, decode_ms_p95=float(np.percentile(lat, 95)) * 1e3,
            decode_bytes_read_per_token=sd["bytes_read"] / a.gen, decode_io_wait_s=sd["io_wait_s"],
            decode_matmul_s=sd["matmul_s"], decode_attn_s=sd["attn_s"],
            decode_storage_GBps=sd["bytes_read"] / lat.sum() / 1e9,
            cpu_utilisation_cores=cpu / wall))
    rss, hwm = vz_lib.rss_mb()
    res = dict(file=os.path.basename(a.vzm), file_bytes=os.path.getsize(a.vzm), mode=a.mode, open_s=t_open,
               open_bytes_read=st_open["bytes_read"], resident_weight_bytes=st_open["resident_weight_bytes"],
               kv_cache_bytes_allocated=st_open["kv_cache_bytes"],
               kv_bytes_per_token=st_open["kv_cache_bytes"] / (a.prompt_len + a.gen + 8),
               rss_before_open_mb=rss0, rss_mb=rss, rss_peak_mb=hwm, threads=os.cpu_count(), runs=runs)
    m.close()
    print(json.dumps(res, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
        json.dump(res, open(a.out, "w"), indent=1)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("ppl")
    p.add_argument("--hf", required=True)
    p.add_argument("--vzm", nargs="*", default=[])
    p.add_argument("--torch", action="store_true")
    p.add_argument("--tokens", type=int, default=2048)
    p.add_argument("--ctx", type=int, default=512)
    p.add_argument("--wiki", default=WIKI)
    p.add_argument("--mode", choices=["ram", "stream"], default="ram")
    p.add_argument("--out")
    q = sub.add_parser("perf")
    q.add_argument("--hf", required=True)
    q.add_argument("--vzm", required=True)
    q.add_argument("--mode", choices=["ram", "stream"], default="ram")
    q.add_argument("--prompt-len", type=int, default=128)
    q.add_argument("--gen", type=int, default=64)
    q.add_argument("--reps", type=int, default=2)
    q.add_argument("--io-threads", type=int, default=4)
    q.add_argument("--ring", type=int, default=3)
    q.add_argument("--wiki", default=WIKI)
    q.add_argument("--out")
    a = ap.parse_args()
    cmd_ppl(a) if a.cmd == "ppl" else cmd_perf(a)


if __name__ == "__main__":
    main()
