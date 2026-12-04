#!/usr/bin/env python3
"""VOID ZERO — the attention core of the REAL Kimi K3.1 MLA/DSA layers on the VZX-H v2 engine RTL (HDL-SIM).

Input: per MLA layer, the per-head tensors captured from a real-weights run (tools/vz_kimi_generate.py
--capture-mla -> <run>.mla.npz): q [T][96*192] (128 NoPE + 64 "rope" dims, no rotation: mla_use_nope),
k_nope = W_uk c and v = W_uv c over the latent cache [n][96*128], the shared k_rope [n][64], and the VOID CPU result
(vz_mla_sparse, absorbed form) [T][96*128].
Mapping onto rtl/vz_attn2.sv (ATTD: scores = q.K_j * scale, softmax, sum p_j V_j over a KV cache, one head dim D):
K_j = [k_nope_j,h | k_rope_j] (D = 192), V_j = [v_j,h | 0 x 64] (zero padding, so output columns 128..191 are 0 and
0..127 are the MLA output), scale = 192^-0.5 (vLLM: qk_head_dim^-0.5, no YaRN mscale), causal length n = pos + t + 1.
DSA: the indexer selects every cached position while n <= index_topk (2048) — checked from the captured selection —
so dense attention over the cache is the DSA result here.
Checked: engine memory == device model (tools/vz_a5.py seq2_exec) bit for bit; output vs the VOID CPU path and vs an
independent float64 non-absorbed computation. HDL-SIM cycles; no frequency.
    python3 tools/vz_kimi_hdl_mla.py results/kimi_k31/<run>.mla.npz results/kimi_k31/<run>_hdl_mla.json
"""
import json
import os
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_a5 as A  # noqa: E402

AW, L, DMAX, IAW = 20, 16, 256, 10     # IAW 10: 1024-instruction program memory (T x 96 ATTD + END)
H, DN, DR, DV = 96, 128, 64, 128
D = DN + DR
SCA, SCR, Q0 = 16400, 16416, 1 << 15   # descriptor addresses are 32-bit (rtl/vz_attn2.sv)


def f32(a):
    return np.asarray(a, np.float32).view(np.uint32)


def run(npz, out_json):
    z = np.load(npz)
    keys = [tuple(int(v) for v in k) for k in z["keys"]]
    tmp = tempfile.mkdtemp(prefix="kmla_")
    ext = os.path.join(tmp, "empty.bin")
    with open(ext, "wb") as f:
        f.write(b"\0" * 64)
    extb = A.read_bytes(ext)
    t0 = time.time()
    exe = A.compile_engine2(AW, L, DMAX, IAW=IAW)
    build_s = time.time() - t0
    rows = []
    for (l, pos) in keys:
        q, kn, v, kr, cpu = (z[f"{f}_{l}_{pos}"] for f in ("q", "kn", "v", "kr", "out"))
        nsel = z[f"nsel_{l}_{pos}"]
        T, n = q.shape[0], kn.shape[0]
        assert n == pos + T and all(int(nsel[t]) == pos + t + 1 for t in range(T)), "DSA did not select every position"
        mem = np.zeros(1 << AW, np.uint32)
        mem[SCA] = f32([D ** -0.5])[0]
        Kc = np.concatenate([kn.reshape(n, H, DN), np.broadcast_to(kr[:, None, :], (n, H, DR))], -1)       # [n][H][192]
        Vc = np.concatenate([v.reshape(n, H, DV), np.zeros((n, H, D - DV), np.float32)], -1)
        OUT = Q0 + T * H * D                                   # q | out | K cache | V cache, packed
        KC = OUT + T * H * D
        VC = KC + n * H * D
        assert VC + n * H * D <= (1 << AW)
        mem[Q0:Q0 + T * H * D] = f32(q.reshape(-1))
        mem[KC:KC + n * H * D] = f32(Kc.reshape(-1))
        mem[VC:VC + n * H * D] = f32(Vc.reshape(-1))
        P, da = [], 0
        for t in range(T):
            for h in range(H):
                w = [Q0 + (t * H + h) * D, KC + h * D, VC + h * D, pos + t + 1, D, OUT + (t * H + h) * D, SCA, SCR, 1,
                     H * D, 0, 0]
                mem[da:da + 12] = w
                P.append(A.h2_ins("ATTD", a=da))
                da += 12
        assert da < SCA
        P.append(A.h2_ins("END"))
        assert len(P) <= (1 << IAW), "program larger than the engine's program memory"
        ref = mem.copy()
        ms = A.seq2_exec(ref, P, extb, L=L, DMAX=DMAX)
        assert ms["err"] == "done", ms
        out, st, _, _ = A.run_tb_engine2(mem, P, ext, AW=AW, L=L, DMAX=DMAX, exe=exe)
        eo = out[OUT:OUT + T * H * D].view(np.float32).reshape(T, H, D)
        o = eo[:, :, :DV].reshape(T, H * DV).astype(np.float64)
        pad_zero = bool((eo[:, :, DV:] == 0).all())
        # independent float64, non-absorbed
        q64 = q.reshape(T, H, D).astype(np.float64)
        K64, V64 = Kc.astype(np.float64), v.reshape(n, H, DV).astype(np.float64)
        r64 = np.empty((T, H, DV))
        for t in range(T):
            m = pos + t + 1
            s = np.einsum("hd,jhd->hj", q64[t], K64[:m]) * D ** -0.5
            p = np.exp(s - s.max(1, keepdims=True))
            p /= p.sum(1, keepdims=True)
            r64[t] = np.einsum("hj,jhv->hv", p, V64[:m])
        r64 = r64.reshape(T, H * DV)
        sc = np.abs(r64).max()
        rows.append(dict(layer=l, pos=pos, queries=T, cache_len=n, attd=T * H, cycles=st["cycles"], err=st["err"],
                         memory_bit_exact_vs_model=bool(np.array_equal(out, ref)), padded_columns_zero=pad_zero,
                         rel_vs_cpu_void=float(np.abs(o - cpu.astype(np.float64)).max() / sc),
                         rel_vs_float64=float(np.abs(o - r64).max() / sc),
                         cpu_void_rel_vs_float64=float(np.abs(cpu.astype(np.float64) - r64).max() / sc)))
        print(rows[-1], flush=True)
    summ = dict(layers=len({r["layer"] for r in rows}), runs=len(rows), build_seconds=round(build_s, 1),
                all_memory_bit_exact=all(r["memory_bit_exact_vs_model"] and r["err"] == 0 for r in rows),
                all_padding_zero=all(r["padded_columns_zero"] for r in rows),
                max_rel_vs_cpu_void=max(r["rel_vs_cpu_void"] for r in rows),
                max_rel_vs_float64=max(r["rel_vs_float64"] for r in rows),
                total_attd=sum(r["attd"] for r in rows), total_cycles=sum(r["cycles"] for r in rows))
    res = dict(label="HDL-SIM (Verilator): real Kimi K3.1 MLA attention (captured q / K / V of every MLA layer) on "
                     "rtl/vz_engine2.sv ATTD (vz_attn2 on the SIMD VPU); cycles only",
               source=os.path.basename(npz), engine=dict(AW=AW, L=L, DMAX=DMAX, IAW=IAW), summary=summ, runs=rows)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    print(json.dumps(run(sys.argv[1], sys.argv[2])["summary"], indent=1))
