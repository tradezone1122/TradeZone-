#!/usr/bin/env python3
"""VOID ZERO — K8 measurement BEFORE any shared-x-quantisation change: what does one QMVD cost on rtl/vz_engine2.sv,
split into (a) activation quantisation of x (fp32 -> int8 groups of 64, once per QMVD unless `reuse`), (b) the fixed
fill / drain per QMVD, (c) the per-row streaming part — as a function of M (rows) at the K of the OLMoE layer.

Method (HDL-SIM, Verilator, same engine build parameters as the multi-engine runs: L 16, QWDW 256, QACT_AW 7):
  c(M)        = cycles of [QMVD(M, K, reuse 0), END]
  c_reuse(M)  = cycles of [QMVD(64, K), QMVD(M, K, reuse 1), END] - cycles of [QMVD(64, K), END]
  quantisation cost q = c(M) - c_reuse(M)   (independent of M if the model is right; checked)
  fixed + per-row: least-squares fit of c_reuse(M) = f + r * M
Every run's memory is checked bit-exact against the device model (tools/vz_a5.py seq2_exec).
Then the tensor-parallel overhead of slicing a QMVD over NE engines is  (NE - 1) * (q + f)  engine-cycles, of which
(NE - 1) * q is what a shared (quantise once, multicast int8) x would remove.
    python3 tools/vz_measure_xq.py results/a_items/shared_xq_measure.json
"""
import json
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import vz_a5 as A  # noqa: E402

AW, L, DMAX, QACT_AW = 17, 16, 2048, 7


def rand_q4(rng, M, K):
    G = K // 64
    codes = rng.integers(0, 16, (M, G, 64))
    packed = (codes[:, :, :32] | (codes[:, :, 32:] << 4)).astype(np.uint8)
    s = rng.uniform(0.002, 0.05, (M, G)).astype(np.float16)
    m = (-rng.uniform(0.01, 0.4, (M, G))).astype(np.float16)
    meta = s.view(np.uint16).astype(np.uint32) | (m.view(np.uint16).astype(np.uint32) << 16)
    return packed.tobytes(), meta.astype("<u4").tobytes()


def main(out):
    rng = np.random.default_rng(11)
    tmp = tempfile.mkdtemp(prefix="xq_")
    exe = A.compile_engine2(AW, L, DMAX, QACT_AW=QACT_AW)
    res = {}
    for K in (1024, 2048):
        Mmax = 2048
        c, m = rand_q4(rng, Mmax, K)
        img = A.ExtImage()
        co, mo = img.add(c), img.add(m)
        ext = os.path.join(tmp, f"w{K}.bin")
        img.write(ext)
        extb = A.read_bytes(ext)
        x = rng.standard_normal(K).astype(np.float32)

        def cycles(descs):
            mem = np.zeros(1 << AW, np.uint32)
            mem[4096:4096 + K] = x.view(np.uint32)
            P = []
            for i, d in enumerate(descs):
                mem[100 + 12 * i:100 + 12 * i + 11] = np.array(d, np.uint32)
                P.append(A.h2_ins("QMVD", a=100 + 12 * i))
            P.append(A.h2_ins("END"))
            ref = mem.copy()
            assert A.seq2_exec(ref, P, extb, L=L, DMAX=DMAX, QACT_AW=QACT_AW)["err"] == "done"
            o, st, _, _ = A.run_tb_engine2(mem, P, ext, AW=AW, L=L, DMAX=DMAX, exe=exe)
            assert st["err"] == 0 and np.array_equal(o, ref), "engine != model"
            return st["cycles"]
        base = cycles([A.qmv_desc(co, mo, 64, K, 4096, 16384, blk=64)])
        rows = []
        for M in (64, 128, 256, 336, 512, 688, 1024, 2048):  # blk: multiple of the lane count
            c0 = cycles([A.qmv_desc(co, mo, M, K, 4096, 16384, blk=min(M, 1024))])
            c1 = cycles([A.qmv_desc(co, mo, 64, K, 4096, 16384, blk=64),
                         A.qmv_desc(co, mo, M, K, 4096, 32768, reuse=1, blk=min(M, 1024))]) - base
            rows.append(dict(M=M, cycles=c0, cycles_reuse=c1, quantisation=c0 - c1))
            print(K, rows[-1], flush=True)
        Ms = np.array([r["M"] for r in rows], float)
        cr = np.array([r["cycles_reuse"] for r in rows], float)
        r_, f_ = np.polyfit(Ms, cr, 1)
        q = float(np.median([r["quantisation"] for r in rows]))
        res[f"K{K}"] = dict(rows=rows, quantisation_cycles_median=q, fixed_cycles_fit=round(float(f_), 1),
                            cycles_per_row_fit=round(float(r_), 3),
                            tp_overhead_per_qmvd_3_engines=round(2 * (q + f_), 1),
                            removable_by_shared_x_3_engines=round(2 * q, 1),
                            tp_overhead_per_qmvd_7_engines=round(6 * (q + f_), 1),
                            removable_by_shared_x_7_engines=round(6 * q, 1))
    d = dict(label="HDL-SIM (Verilator) rtl/vz_engine2.sv, single QMVD cycle decomposition; testbench memory latency 0; "
                   "cycles only", engine=dict(AW=AW, L=L, DMAX=DMAX, QACT_AW=QACT_AW, QWDW=256), results=res)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    json.dump(d, open(out, "w"), indent=1)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "rows"} for k, v in res.items()}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
