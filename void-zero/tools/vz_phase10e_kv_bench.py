#!/usr/bin/env python3
"""Phase 10E task 2 benchmark: VOID runtime KV modes at long context (MEASURED on this CPU).
  own_f32 : runtime-owned contiguous F32 (VZX v0 reference)       engine_f32 : engine paged F32 (exact)
  engine_q8 : engine paged INT8 + per-head scale (APPROXIMATE)
Teacher-forced prefill of C tokens in chunks of 128 (all logits) -> perplexity at checkpoints and logits error vs F32;
then 16 decode steps at context C (latency). KV memory as allocated.
    python3 tools/vz_phase10e_kv_bench.py --case qwen --ctx 4096 --out results/phase10e/kv/kv_qwen.json"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib
from voidc.voidc import compile_source
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CASES = {"qwen": ("qwen2", None, "/home/user/models/vzm/qwen2.5-0.5b-q4.vzm", "/home/user/models/data/qwen_long_eval.npy"),
         "olmoe": ("olmoe", "olmoe", "/home/user/models/vzm/olmoe-1b-7b-q4.vzm", "/home/user/models/data/olmoe_long_eval.npy")}


def lse_nll(lg, tg):
    lg = lg.astype(np.float64); mx = lg.max(1, keepdims=True)
    return np.log(np.exp(lg - mx).sum(1)) + mx[:, 0] - lg[np.arange(len(tg)), tg]


def run(case, mode, C):
    src, entry, vzm, data = CASES[case]
    out = f"/tmp/kvb_{case}.vzx"
    compile_source(open(os.path.join(ROOT, "lang", src + ".void")).read(), out, entry=entry, model_override=vzm)
    ids = np.load(data).tolist()[:C + 17]
    m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=C + 32)
    if mode == "engine_q8":
        m.set_kv(vz_lib.Model.KV_Q8)
    rt = vz_lib.Runtime(out, m, max_t=128, max_seq=C + 32)
    rt.set_backend("cpu", None, True)
    if mode != "own_f32":
        rt.set_kv_mode(True)
    nll, logits_keep, t0 = [], [], time.perf_counter()
    for s in range(0, C, 128):
        lg = rt.run(ids[s:s + 128], pos=s, out_all=True)
        nll.append(lse_nll(lg, np.array(ids[s + 1:s + 129])))
        logits_keep.append(lg[::16].astype(np.float32))           # every 16th position, for the error vs F32
    t_pre = time.perf_counter() - t0
    nll = np.concatenate(nll)[:C - 1]
    t1 = time.perf_counter()
    for i in range(16):
        rt.run([ids[C + i]], pos=C + i)
    dec = (time.perf_counter() - t1) / 16
    st, sm = rt.stats(), m.stats()
    kv = st["kv_bytes"] if mode == "own_f32" else sm["kv_cache_bytes"]
    ck = {c: float(np.exp(nll[:c - 1].mean())) for c in (128, 512, 1024, 2048, 4096) if c <= C}
    rt.close(); m.close()
    return dict(mode=mode, context=C, kv_mb=kv / 2**20, ppl_at=ck, prefill_tok_s=C / t_pre, decode_ms_at_context=dec * 1e3,
                sample_logits=np.concatenate(logits_keep))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--case"); ap.add_argument("--ctx", type=int); ap.add_argument("--out")
    a = ap.parse_args()
    res = {}
    for mode in ("own_f32", "engine_f32", "engine_q8"):
        res[mode] = run(a.case, mode, a.ctx)
        print(mode, {k: v for k, v in res[mode].items() if k != "sample_logits"}, file=sys.stderr)
    ref = res["own_f32"]["sample_logits"]
    for mode, r in res.items():
        x = r.pop("sample_logits")
        r["identical_to_own_f32"] = bool(np.array_equal(x, ref))
        d = np.linalg.norm(x - ref, axis=1) / np.linalg.norm(ref, axis=1)
        r["logits_rel_l2_mean"], r["logits_rel_l2_max"] = float(d.mean()), float(d.max())
        r["top1_agreement"] = float((x.argmax(1) == ref.argmax(1)).mean())
    json.dump(dict(case=a.case, note="MEASURED on a 4-core KVM CPU; engine_q8 is approximate", modes=res), open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
