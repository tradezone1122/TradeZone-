"""A1 / A2: attention cycles per n*D in HDL simulation (rtl/vz_attn2.sv + rtl/vz_vpu_simd.sv), bit-exact vs
tools/vz_simd.py, accuracy vs float64.  python3 results/a1a2/measure_attn.py -> results/a1a2/attn_cycles.json"""
import json, os, sys, time
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_simd as S, vz_vpu as V
CASES = [(128, 64, 1, 16, 16), (128, 64, 1, 8, 16), (1024, 128, 1, 16, 19), (1024, 128, 1, 8, 19), (1024, 128, 4, 16, 19)]
out = []
for n, D, G, L, AW in CASES:
    mem, da, p, (q, K, Vv, sc) = S.attn2_layout(n, D, G, 1 << AW, kv_heads=1, kvh=0, rng=np.random.default_rng(n + D))
    ref = mem.copy(); mcyc = S.attn2_exec(ref, p, L)
    t = time.time(); o, st, _ = S.run_tb_attn2(mem, da, L=L, AW=AW)
    f = o[p["out"]:p["out"] + G * D].view(np.float32).reshape(G, D)
    rel = max(float(np.abs(f[g] - S.attn_ref_f64(q[g], K, Vv, sc)).max() / np.abs(S.attn_ref_f64(q[g], K, Vv, sc)).max()) for g in range(G))
    old = sum(V.vpu_cycles(c[0], c[1]) for c in V.attn_cmds(0, 0, 0, n, D, 0, 0, 0)) * G
    r = dict(n=n, D=D, G=G, L=L, rtl_cycles=st["cycles"], vpu_cycles=st["vpu_cycles"], model_cycles=mcyc,
             bit_exact=bool((o == ref).all()), err=st["err"], rel_err_vs_f64=rel,
             cycles_per_nD=st["cycles"] / (n * D * G), scalar_vpu_cycles_model=old, scalar_cycles_per_nD=old / (n * D * G),
             speedup_vs_scalar=old / st["cycles"], sim_seconds=round(time.time() - t, 1))
    print(r, flush=True)
    out.append(r)
json.dump(dict(label="HDL-SIM (Icarus): cycles, no clock frequency; scalar = rtl/vz_attn.sv cycle model "
               "(tools/vz_vpu.py vpu_cycles, checked against its RTL in tests/test_rtl_engine.py)", cases=out),
          open(os.path.join(ROOT, "results", "a1a2", "attn_cycles.json"), "w"), indent=1)
