"""VOID ZERO — SPEED-B1 pack-store check on REAL Kimi K3.1 weights (CPU).

Pass 1: the first N layers run with --pack and an empty PackStore: BF16 is streamed, packed once, written (atomic,
SHA-256).  Pass 2: a fresh model with the same store: the packed tensors are read from the store and the BF16
originals are NOT fetched.  Checks: identical hidden state (bit-exact), hub bytes of pass 2 vs pass 1, quantisation
time of pass 2 = 0, all files verify.  Disk on this machine limits N (one layer of Q8 ~ 1.2 GB).
"""
import argparse, json, os, shutil, sys, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_kimi_pack as KP  # noqa: E402


def run(ids, layers, fmt, keep, store):
    m = KP.KimiPacked(fmt=fmt, keep=keep, store=KP.PackStore(store), max_seq=len(ids) + 8)
    t = time.time()
    h = m.forward(ids, stop_after=layers)
    st = dict(seconds=round(time.time() - t, 1), hub=m.hub.stats(),
              pstat={k: round(v, 2) if isinstance(v, float) else v for k, v in m.pstat.items()},
              trace=m.trace)
    return h, st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="results/kimi_k31/gen_paris.json")
    ap.add_argument("--layers", type=int, default=1)
    ap.add_argument("--fmt", default="q8")
    ap.add_argument("--keep", type=int, default=8)
    ap.add_argument("--store", required=True, help="empty directory (deleted at the end unless --keep-store)")
    ap.add_argument("--keep-store", action="store_true")
    ap.add_argument("--out", default="results/kimi_k31/pack_store_check.json")
    a = ap.parse_args()
    if os.path.exists(a.store) and os.listdir(a.store):
        sys.exit(f"{a.store} is not empty")
    ids = json.load(open(a.ref))["prompt_ids"]
    h1, s1 = run(ids, a.layers, a.fmt, a.keep, a.store)
    h2, s2 = run(ids, a.layers, a.fmt, a.keep, a.store)
    st = KP.PackStore(a.store)
    ver = st.verify_all()
    res = dict(label="CPU (real weights, network-streamed BF16 in pass 1, local disk store in pass 2)",
               layers=a.layers, fmt=a.fmt, keep=a.keep, prompt_ids=ids, pass1_write=s1, pass2_read=s2,
               store_files=len(ver), store_bytes=sum(os.path.getsize(st.path(n)) for n in ver),
               all_verified=all(ver.values()), hidden_bit_identical=bool(np.array_equal(h1, h2)),
               hub_bytes_ratio=round(s2["hub"]["bytes"] / max(s1["hub"]["bytes"], 1), 4))
    print(json.dumps({k: v for k, v in res.items() if k not in ("pass1_write", "pass2_read")}, indent=1))
    json.dump(res, open(a.out, "w"), indent=1)
    if not a.keep_store:
        shutil.rmtree(a.store)
    ok = res["all_verified"] and res["hidden_bit_identical"] and s2["pstat"]["quant_s"] == 0
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
