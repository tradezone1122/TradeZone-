#!/usr/bin/env python3
"""VOID ZERO — Kimi K3.1 MoE routing of the REAL model on the VZX-H v2 engine RTL (HDL-SIM, Verilator).

Input: the router logits (fp32, [896]) and the e_score_correction_bias of every MoE layer / position captured from a
real-weights run (tools/vz_kimi_generate.py -> <run>.router.npz), plus the ids / weights the VOID CPU path chose.
Each (layer, position) becomes one ROUTE instruction (sub = 16 | sigmoid; E 896; routed_scaling_factor 1.0) of a
VZX-H v2 program executed by rtl/vz_engine2.sv (sequencer + vz_moe streaming top-k, SIMD VPU sigmoid) — batched,
up to RPS routes per simulation.
Checked per route: engine memory == device model (tools/vz_a5.py seq2_exec) bit for bit; selected ids == the VOID CPU
path's ids (vz_route_sigmoid) as a set and in order; weights vs the CPU weights and vs an independent float64
computation (sigmoid, + bias for selection, renormalised). Records the ROUTE cycles (HDL-SIM, no frequency).
    python3 tools/vz_kimi_hdl_route.py results/kimi_k31/<run>.router.npz results/kimi_k31/<run>_hdl_route.json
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

AW, L, DMAX = 18, 16, 256
REG = 4096                     # words per route region (layout of tests/test_rtl_topk.py, offset by the region base)
RPS = (1 << 16) // REG         # routes per simulation: instruction address fields are 16 bits (h2_ins), so every
                               # operand address must stay < 65536 (a larger value spills into the next field)


def f32(a):
    return np.asarray(a, np.float32).view(np.uint32)


def run(npz, out_json, max_routes=None):
    z = np.load(npz)
    keys, logits, ids_cpu, w_cpu = z["keys"], z["logits"], z["ids"], z["w"]
    bias = {int(l): b for l, b in zip(z["bias_layers"], z["bias"])}
    n = len(keys) if max_routes is None else min(len(keys), max_routes)
    E, k = logits.shape[1], ids_cpu.shape[1]
    tmp = tempfile.mkdtemp(prefix="kroute_")
    ext = os.path.join(tmp, "empty.bin")
    with open(ext, "wb") as f:
        f.write(b"\0" * 64)
    extb = A.read_bytes(ext)
    t0 = time.time()
    exe = A.compile_engine2(AW, L, DMAX)
    build_s = time.time() - t0
    rows, sims, cyc_total = [], 0, 0
    for s0 in range(0, n, RPS):
        idx = list(range(s0, min(n, s0 + RPS)))
        mem = np.zeros(1 << AW, np.uint32)
        P = []
        for j, i in enumerate(idx):
            R = j * REG
            l = int(keys[i][0])
            assert R + 4000 < (1 << 16), "ROUTE operand address exceeds the 16-bit instruction field"
            mem[R:R + E] = f32(logits[i])
            mem[R + 1000:R + 1000 + E] = f32(bias[l])
            mem[R + 4000] = f32([1.0])[0]
            P.append(A.h2_ins("ROUTE", sub=k | 64, ln=E, a=R, b=R + 1000, d=R + 1950, x0=R + 1990, x1=R + 2100, s=R + 4000))
        P.append(A.h2_ins("END"))
        ref = mem.copy()
        ms = A.seq2_exec(ref, P, extb, L=L, DMAX=DMAX)
        assert ms["err"] == "done", ms
        out, st, _, _ = A.run_tb_engine2(mem, P, ext, AW=AW, L=L, DMAX=DMAX, exe=exe)
        sims += 1
        cyc_total += st["cycles"]
        mem_ok = bool(np.array_equal(out, ref)) and st["err"] == 0
        for j, i in enumerate(idx):
            R = j * REG
            l, pos = int(keys[i][0]), int(keys[i][1])
            hid = out[R + 1990:R + 1990 + k].astype(np.int64).tolist()
            hw = out[R + 1950:R + 1950 + k].view(np.float32).astype(np.float64)
            sg = 1 / (1 + np.exp(-logits[i].astype(np.float64)))
            sel = np.argsort(-(sg + bias[l].astype(np.float64)), kind="stable")[:k]
            w64 = sg[sel] / sg[sel].sum()
            cpu = ids_cpu[i].tolist()
            rows.append(dict(layer=l, pos=pos, memory_bit_exact_vs_model=mem_ok,
                             ids_equal_cpu_ordered=hid == cpu, ids_equal_cpu_set=sorted(hid) == sorted(cpu),
                             ids_equal_float64_set=sorted(hid) == sorted(sel.tolist()),
                             w_max_abs_vs_cpu=(max(abs(dict(zip(hid, hw))[e] - float(dict(zip(cpu, w_cpu[i]))[e])) for e in cpu)
                                               if sorted(hid) == sorted(cpu) else None),
                             w_max_abs_vs_float64=float(np.abs(np.sort(hw) - np.sort(w64)).max())))
    summ = dict(routes=len(rows), simulations=sims, build_seconds=round(build_s, 1),
                all_memory_bit_exact=all(r["memory_bit_exact_vs_model"] for r in rows),
                ids_equal_cpu_set=sum(r["ids_equal_cpu_set"] for r in rows),
                ids_equal_cpu_ordered=sum(r["ids_equal_cpu_ordered"] for r in rows),
                ids_equal_float64_set=sum(r["ids_equal_float64_set"] for r in rows),
                max_w_abs_vs_cpu=max((r["w_max_abs_vs_cpu"] or 0.0) for r in rows),
                max_w_abs_vs_float64=max(r["w_max_abs_vs_float64"] for r in rows),
                total_cycles=int(cyc_total), cycles_per_route=round(cyc_total / max(len(rows), 1), 1),
                layers=sorted({r["layer"] for r in rows}))
    res = dict(label="HDL-SIM (Verilator): real Kimi K3.1 router logits (captured from the real-weights run) through "
                     "rtl/vz_engine2.sv ROUTE (E 896, top-16, sigmoid + correction bias, renormalised); cycles only",
               source=os.path.basename(npz), engine=dict(AW=AW, L=L, DMAX=DMAX), summary=summ, routes=rows)
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(res, f, indent=1)
    return res


if __name__ == "__main__":
    r = run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
    print(json.dumps(r["summary"], indent=1))
