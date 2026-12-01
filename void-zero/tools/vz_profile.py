#!/usr/bin/env python3
"""VOID ZERO — profiling inputs for the residency planner (measured, not assumed).

    python3 tools/vz_profile.py --hf <olmoe_dir> --vzm model.vzm --out results/phase7b/calibration_olmoe_q4.json

Produces:
  1. token files for the experiments (so budget runs never import the tokenizer):
       <data>/<name>_prompt64.npy   evaluation prompt  (WikiText-2 test, tokens [0,64))
       <data>/<name>_ppl1024.npy    perplexity tokens  (tokens [0,1024))
       <data>/<name>_calib.npy      calibration text   (tokens [100000,100512)  -- disjoint from the above)
  2. an expert-selection TRACE on the calibration text: for every decoded token and every layer, the
     top-k experts chosen by the router (read from the engine's own router logits) -> <out>.trace.npz
  3. measured storage access costs:
       t_batch[p]        seconds to read p expert blocks concurrently with O_DIRECT (p = 1..8)
       dense_stream_s    effective stall per STREAMED dense layer during decode (ring prefetch overlaps
                         part of it with compute), measured with every expert cached
       embd_row_s        seconds to read one embedding row (3 small O_DIRECT reads)
  4. the reference outputs (RAM mode, no limits) used to check correctness of every budget run:
       last-position logits of the prompt and 32 greedy tokens -> <out>.reference.npz
"""
import argparse
import json
import mmap
import os
import random
import sys
import threading
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_eval  # noqa: E402
import vz_import  # noqa: E402
import vz_lib  # noqa: E402


def measure_batch_reads(path, ents, reps=12):
    """seconds for p concurrent O_DIRECT reads of distinct expert blocks (block = gate|up|down)."""
    blocks = {}
    for e in ents:
        if ".exp." in e["name"]:
            key = e["name"].rsplit(".", 1)[0]
            lo, hi = blocks.get(key, (1 << 62, 0))
            blocks[key] = (min(lo, e["offset"]), max(hi, e["offset"] + e["nbytes"]))
    spans = [(lo // 4096 * 4096, (hi + 4095) // 4096 * 4096 - lo // 4096 * 4096) for lo, hi in blocks.values()]
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    size = max(s for _, s in spans)
    bufs = [mmap.mmap(-1, size) for _ in range(8)]
    rnd = random.Random(7)
    out = {}
    for p in range(1, 9):
        ts = []
        for _ in range(reps):
            pick = rnd.sample(spans, p)
            th = [threading.Thread(target=lambda b, o, n: os.preadv(fd, [memoryview(b)[:n]], o), args=(bufs[i], o, n))
                  for i, (o, n) in enumerate(pick)]
            t0 = time.perf_counter()
            for t in th:
                t.start()
            for t in th:
                t.join()
            ts.append(time.perf_counter() - t0)
        out[p] = float(np.median(ts))
    os.close(fd)
    return out, int(np.median([s for _, s in spans]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--vzm", required=True)
    ap.add_argument("--name", default="olmoe")
    ap.add_argument("--data", default="/home/user/models/data")
    ap.add_argument("--calib-gen", type=int, default=256)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    tok = vz_lib.load_tokenizer(a.hf)
    allids = vz_eval.wikitext_ids(tok, 100512, vz_eval.WIKI)
    files = {"prompt64": allids[:64], "ppl1024": allids[:1024], "calib": allids[100000:100512]}
    for k, v in files.items():
        np.save(os.path.join(a.data, f"{a.name}_{k}.npy"), np.array(v, dtype=np.int32))
    print("[profile] token files written")

    meta, ents = vz_import.read_vzm(a.vzm)
    res = {"file": os.path.basename(a.vzm)}

    # ---- reference outputs (RAM mode)
    m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_RAM, max_seq=512)
    ids = files["prompt64"]
    ref_logits = m.forward(ids, 0)
    lg, pos, gen = ref_logits, len(ids), []
    for _ in range(32):
        t = int(np.argmax(lg))
        gen.append(t)
        lg = m.forward([t], pos)
        pos += 1
    np.savez(a.out.replace(".json", ".reference.npz"), logits=ref_logits, greedy=np.array(gen, np.int32))
    res["reference_greedy_text"] = tok.decode(gen)

    # ---- expert-selection trace on the calibration text (prefill 64 tokens, then greedy decode)
    K, L = m.h.top_k, m.h.n_layers
    cal = files["calib"][:64]
    cap = {}
    m.capture(cap)
    lg = m.forward(cal, 0)
    pos, trace = len(cal), []
    for _ in range(a.calib_gen):
        cap.clear()
        t = int(np.argmax(lg))
        lg = m.forward([t], pos)
        pos += 1
        sel = np.stack([np.argsort(-cap[("router", l)])[:K] for l in range(L)])
        trace.append(np.sort(sel, axis=1))
    m.capture(None)
    m.close()
    trace = np.array(trace, dtype=np.int16)          # [tokens][layers][k]
    np.savez(a.out.replace(".json", ".trace.npz"), trace=trace)
    res["trace_tokens"] = int(trace.shape[0])
    print(f"[profile] trace {trace.shape}")

    # ---- storage access costs
    tb, blk = measure_batch_reads(a.vzm, ents)
    res["t_batch"] = tb
    res["expert_block_bytes"] = blk
    print("[profile] t_batch", {k: round(v * 1e3, 2) for k, v in tb.items()}, "ms")

    m = vz_lib.Model(a.vzm, mode=vz_lib.MODE_STREAM, max_seq=256, io_threads=4, ring=3)
    E = m.h.n_experts
    m.set_plan([0] * L, [E] * L, True)                # all experts cacheable, all dense streamed
    lg = m.forward(ids, 0)
    pos = len(ids)
    for _ in range(8):                                # warm the expert cache
        t = int(np.argmax(lg)); lg = m.forward([t], pos); pos += 1
    m.reset_stats()
    n = 24
    t0 = time.perf_counter()
    for _ in range(n):
        t = int(np.argmax(lg)); lg = m.forward([t], pos); pos += 1
    dt = time.perf_counter() - t0
    st = m.stats()
    res["dense_stream_s"] = (st["io_wait_s"] - st["expert_load_s"]) / n / L
    res["decode_compute_s_per_token"] = (dt - st["io_wait_s"]) / n
    # embedding row cost
    m.set_plan([0] * L, [E] * L, False)
    m.reset_stats()
    t0 = time.perf_counter()
    for i in range(16):
        m.forward([ids[i]], i)
    st2 = m.stats()
    res["embd_row_bytes"] = st2["embedding_bytes_read"] / 16
    m.close()
    res["embd_row_s"] = res["embd_row_bytes"] / 3 / 4096 * tb[1] * 4096 / blk if blk else 0.0
    print(f"[profile] dense_stream_s={res['dense_stream_s'] * 1e3:.2f} ms/layer, "
          f"compute={res['decode_compute_s_per_token'] * 1e3:.1f} ms/token")
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"[profile] wrote {a.out}")


if __name__ == "__main__":
    main()
