#!/usr/bin/env python3
"""Phase 9 M1 benchmark: VOID ISA runtime overhead. A program of 384 VQMV instructions (gate/up/down of 8 experts
in 16 layers = the expert matrices of one OLMoE decode token, T=1) is executed by the runtime; the time spent
inside the kernels vs the whole run gives the interpreter overhead per instruction. Same kernels are timed
directly (vz_matmul_blob through ctypes, one call per matrix) for reference."""
import ctypes as C
import json
import os
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
import vz_import  # noqa: E402
import vz_lib  # noqa: E402
from voidc import vzx  # noqa: E402

VZM = "/home/user/models/vzm/olmoe-1b-7b-q4.vzm"
m = vz_lib.Model(VZM, mode=vz_lib.MODE_RAM, max_seq=16)
p = vzx.Program()
x, g, y = p.reg("x", 2048), p.reg("g", 1024), p.reg("y", 2048)
names = []
for l in range(16):
    for e in range(8):
        for s, (dst, src) in (("w_gate", (g, x)), ("w_up", (g, x)), ("w_down", (y, g))):
            names.append(f"blk.{l}.exp.{e * 8}.{s}")
            p.ins("QMV", (dst, src), (p.weight(names[-1]),))
p.ins("END")
path = p.save(os.path.join(tempfile.mkdtemp(), "experts.vzx"))
rt = vz_lib.Runtime(path, m, max_t=1, max_seq=1)
X = np.random.default_rng(1).standard_normal((1, 2048)).astype(np.float32)
res = dict(instructions=len(p.insts) - 1, runs=[])
for rep in range(7):
    rt.reset_stats()
    rt.set_input(x, X)
    t0 = time.perf_counter()
    rt.run(T=1)
    wall = time.perf_counter() - t0
    st = rt.stats()
    k = st["op_seconds"]["QMV"]
    res["runs"].append(dict(wall_s=wall, run_s=st["run_s"], kernel_s=k, overhead_us_per_inst=(st["run_s"] - k) / 384 * 1e6))
# direct kernel calls (same matrices, ctypes loop)
meta, ents = vz_import.read_vzm(VZM)
E = {e["name"]: e for e in ents}
mm = np.memmap(VZM, dtype=np.uint8, mode="r")
blobs = [(bytes(mm[E[n]["offset"]:E[n]["offset"] + E[n]["nbytes"]]), E[n]) for n in names]
L = vz_lib.lib()
fp = lambda a: a.ctypes.data_as(C.POINTER(C.c_float))
Y = np.zeros((1, 2048), np.float32)
d = []
for rep in range(7):
    t0 = time.perf_counter()
    for b, e in blobs:
        L.vz_matmul_blob(e["dtype"], b, e["shape"][0], e["shape"][1], fp(X if e["shape"][1] == 2048 else Y[:, :1024].copy()), 1, fp(Y))
    d.append(time.perf_counter() - t0)
res["direct_ctypes_loop_s"] = d
r = sorted(res["runs"], key=lambda z: z["run_s"])[len(res["runs"]) // 2]
res["median"] = dict(run_ms=r["run_s"] * 1e3, kernel_ms=r["kernel_s"] * 1e3, overhead_us_per_inst=r["overhead_us_per_inst"],
                     direct_ctypes_ms=sorted(d)[3] * 1e3)
print(json.dumps(res["median"], indent=1))
json.dump(res, open(sys.argv[1], "w"), indent=1)
