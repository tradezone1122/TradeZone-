#!/usr/bin/env python3
"""S4: speed (MEASURED, this CPU, single thread: the v2 reference kernels are scalar C, not optimised) and memory
(arithmetic) of the VZX v2 operations at Kimi-K3.1-Pro dimensions taken from its config.json.

    python3 tools/vz_ops2_bench.py --out results/s4/ops2_bench.json
"""
import argparse, ctypes as C, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402

L = vz_lib.lib()
fp, ip = C.POINTER(C.c_float), C.POINTER(C.c_int32)
L.vz_linattn.argtypes = [C.c_int] * 4 + [fp] * 6 + [C.c_int, fp]
L.vz_mla.argtypes = [C.c_int] * 5 + [fp] * 5 + [C.c_int, C.c_int, C.c_float, fp]
L.vz_dsa_select.argtypes = [C.c_int, C.c_int, fp, fp, fp, C.c_int, C.c_int, C.c_int, ip, ip]
L.vz_sparse_attend.argtypes = [C.c_int] * 3 + [fp] * 3 + [ip, ip, C.c_int, C.c_int, fp]
L.vz_route_sigmoid.argtypes = [C.c_int] * 3 + [fp, fp, C.c_int, C.c_int, C.c_int, C.c_float, ip, fp]
P = lambda a: None if a is None else a.ctypes.data_as(ip if a.dtype == np.int32 else fp)


def tm(f, n=3):
    f()
    ts = []
    for _ in range(n):
        t0 = time.perf_counter(); f(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    r = np.random.default_rng(0)
    res = dict(label="speed MEASURED (scalar reference kernels, 1 thread, this CPU); memory = arithmetic from the Kimi config",
               ops={})
    # linear attention (KDA layer: 96 heads x 128 x 128), one decode step and a 256-token scan
    H, dk, dv = 96, 128, 128
    S = np.zeros((H, dk, dv), np.float32)
    for T in (1, 256):
        q, k, v = [r.standard_normal((T, H * dk)).astype(np.float32) * 0.1 for _ in range(3)]
        g, beta = -np.abs(r.standard_normal((T, H * dk)).astype(np.float32)) * 0.05, np.full((T, H), 0.5, np.float32)
        o = np.zeros((T, H * dv), np.float32)
        t = tm(lambda: L.vz_linattn(H, dk, dv, 1, P(S), P(q), P(k), P(v), P(g), P(beta), T, P(o)))
        res["ops"][f"LATT_delta_T{T}"] = dict(seconds=t, us_per_token=t / T * 1e6)
    # MLA (24 layers in Kimi): 96 heads, nope 128, rope 64, v 128, latent 512; context 1024, 1 query
    Hm, dn, dr, dvm, rr, ctx = 96, 128, 64, 128, 512, 1024
    c, kr = r.standard_normal((ctx, rr)).astype(np.float32), r.standard_normal((ctx, dr)).astype(np.float32)
    Wuk, Wuv = r.standard_normal((Hm * dn, rr)).astype(np.float32) * 0.02, r.standard_normal((Hm * dvm, rr)).astype(np.float32) * 0.02
    q = r.standard_normal((1, Hm * (dn + dr))).astype(np.float32)
    out = np.zeros((1, Hm * dvm), np.float32)
    t = tm(lambda: L.vz_mla(Hm, dn, dr, dvm, rr, P(q), P(c), P(kr), P(Wuk), P(Wuv), ctx - 1, 1, C.c_float(1 / np.sqrt(192)), P(out)))
    res["ops"]["MLA_decode_ctx1024"] = dict(seconds=t)
    # DSA indexer (32 heads x 128) + sparse attention top-2048 at context 8192 (GQA stand-in 8 heads x 128)
    HI, dI, ctx2, topk = 32, 128, 8192, 2048
    qI, wI, kI = r.standard_normal((1, HI * dI)).astype(np.float32), r.random((1, HI)).astype(np.float32), r.standard_normal((ctx2, dI)).astype(np.float32)
    sel, ns = np.zeros((1, topk), np.int32), np.zeros(1, np.int32)
    t = tm(lambda: L.vz_dsa_select(HI, dI, P(qI), P(wI), P(kI), ctx2 - 1, 1, topk, P(sel), P(ns)), n=1)
    res["ops"]["DSA_select_ctx8192_top2048"] = dict(seconds=t)
    nh, nkv, hd = 8, 8, 128
    Kc, Vc = r.standard_normal((ctx2, nkv * hd)).astype(np.float32), r.standard_normal((ctx2, nkv * hd)).astype(np.float32)
    qq, o2 = r.standard_normal((1, nh * hd)).astype(np.float32), np.zeros((1, nh * hd), np.float32)
    t = tm(lambda: L.vz_sparse_attend(nh, nkv, hd, P(qq), P(Kc), P(Vc), P(sel), P(ns), topk, 1, P(o2)))
    res["ops"]["SATT_attend_top2048_8heads"] = dict(seconds=t)
    # sigmoid routing 896 experts, top-16, bias
    E, K, T = 896, 16, 64
    lg, b = r.standard_normal((T, E)).astype(np.float32), r.standard_normal(E).astype(np.float32) * 0.1
    ids, w = np.zeros((T, K), np.int32), np.zeros((T, K), np.float32)
    t = tm(lambda: L.vz_route_sigmoid(T, E, K, P(lg), P(b), 1, 1, 1, C.c_float(1.0), P(ids), P(w)))
    res["ops"]["SROUTE_896_top16"] = dict(seconds=t, us_per_token=t / T * 1e6)
    # memory per layer (bytes, f32 storage as in the runtime)
    res["memory"] = {
        "LATT state per KDA layer (96x128x128 f32, constant in context)": H * dk * dv * 4,
        "MLA latent cache per token per layer ((512 + 64) f32)": (rr + dr) * 4,
        "equivalent full MHA KV per token per layer (96 x (192 + 128) f32)": Hm * (dn + dr + dvm) * 4,
        "DSA index-key cache per token per layer (128 f32)": dI * 4,
        "Kimi totals at 128k context, f32: 69 KDA states + 24 MLA latent + 24 index caches": 69 * H * dk * dv * 4 + 24 * 131072 * ((rr + dr) * 4 + dI * 4),
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
