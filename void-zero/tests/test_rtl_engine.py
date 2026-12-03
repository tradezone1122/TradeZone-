#!/usr/bin/env python3
"""H2-H8 RTL tests (Icarus Verilog HDL SIMULATION — not FPGA, not hardware). Every RTL result is compared BIT-EXACTLY
with the models in tools/vz_vpu.py (which share the fp32 semantics of rtl/vz_fp32.svh), and the models are compared
with independent float64 numpy math / the C runtime for accuracy.

* H2 Q8 lane: exact integer dots (random, extremes, 100 real OLMoE Q8 weight groups); FP32 lane: bit-exact rows,
  real OLMoE F32 router rows, accuracy vs float64.
* H3 VPU: all 16 ops (element-wise, exp / sigmoid / silu / rsqrt / recip, reductions), error codes 1-8, cycle model;
  accuracy of exp / rsqrt / recip / sigmoid in ulp.
* H4/H5/H6 engine: VZX-H program with ATT (one head), NORM, ROUTE (softmax and sigmoid + bias), COMB, VPU; error
  handling (illegal instruction, bad parameters); a real VZX program translated to VZX-H vs the C runtime.
* H7 DMA: AXI4 against a random-latency slave: data, 4 KB boundary split, SLVERR / DECERR, descriptor errors,
  protocol monitor (0 violations).
* H8 mesh: 2x2 .. 4x4 random traffic with back-pressure: delivery exactly once, per-flow order, drops of
  mis-addressed packets counted, minimum latency = hops + 1.
* Lint: Verilator -Wall clean for every new module.

    python3 tests/test_rtl_engine.py
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import vz_vpu as V  # noqa: E402

RTL = os.path.join(ROOT, "rtl")
Q8VZM = "/home/user/models/vzm/olmoe-1b-7b-q8.vzm"


REC = {"label": "Icarus Verilog HDL SIMULATION (not FPGA, not hardware); cycles = RTL clock cycles, no clock frequency claimed"}
REC_PATH = os.path.join(ROOT, "results", "h2_h9", "rtl_test_results.json")


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    return o


def f32(a):
    return np.asarray(a, np.float32).view(np.uint32)


@unittest.skipUnless(shutil.which("iverilog") and shutil.which("vvp"), "BLOCKED: Icarus Verilog not installed")
class TestRtlEngine(unittest.TestCase):
    @classmethod
    def tearDownClass(cls):
        import json
        os.makedirs(os.path.dirname(REC_PATH), exist_ok=True)
        old = {}
        if os.path.exists(REC_PATH):
            with open(REC_PATH) as fh:
                old = json.load(fh)
        old.update(_clean(REC))
        with open(REC_PATH, "w") as fh:
            json.dump(old, fh, indent=1, sort_keys=True)

    @unittest.skipUnless(shutil.which("verilator"), "BLOCKED: Verilator not installed")
    def test_lint(self):
        for top, srcs in (("vz_q8_lane", ["vz_q8_lane.sv"]), ("vz_fp32_lane", ["vz_fp32_lane.sv"]),
                          ("vz_vpu", ["vz_vpu.sv"]), ("vz_engine", ["vz_engine.sv", "vz_vpu.sv", "vz_attn.sv", "vz_moe.sv"]),
                          ("vz_dma", ["vz_dma.sv"]), ("vz_mesh", ["vz_mesh.sv", "vz_mesh_router.sv"])):
            p = subprocess.run(["verilator", "--lint-only", "-Wall", "-I.", "--top-module", top] + srcs, cwd=RTL,
                               capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, (top, p.stderr[-1500:]))

    def test_ucode_generated_is_current(self):
        tmp = os.path.join(tempfile.mkdtemp(), "u.svh")
        V.gen_svh(tmp)
        with open(tmp) as a, open(os.path.join(RTL, "vz_vpu_ucode.svh")) as b:
            self.assertEqual(a.read(), b.read(), "rtl/vz_vpu_ucode.svh is stale: python3 tools/vz_vpu.py gen")

    # ---------------------------------------------------------------- H2
    def test_h2_lanes(self):
        r = np.random.default_rng(0)
        codes = r.integers(0, 256, (200, 64)).astype(np.uint8)
        act = r.integers(-128, 128, (200, 64)).astype(np.int8)
        codes[0], act[0], codes[1], act[1], codes[2] = 255, -128, 255, 127, 0
        if os.path.exists(Q8VZM):
            import vz_hdl as H
            dt, blob, (M, K) = V.load_raw(Q8VZM, "blk.3.wq")
            self.assertEqual(dt, 1)
            rc = np.frombuffer(blob, np.uint8, 100 * 64).reshape(100, 64)
            q, _, _ = H.quant_act(r.standard_normal(100 * 64).astype(np.float32))
            codes, act = np.concatenate([codes, rc]), np.concatenate([act, q.reshape(100, 64)])
            _, rb, (Mr, Kr) = V.load_raw(Q8VZM, "blk.3.router")
            W = np.frombuffer(rb, np.float32, Mr * Kr).reshape(Mr, Kr)[:8].copy()
        else:
            W = (r.standard_normal((8, 512)) * 0.05).astype(np.float32)
        W[0, :4] = [1e-39, -1e30, 1e30, 0]          # subnormal (flushed), large cancelling values (Inf/NaN excluded: canonical NaN, see vz_fp32.svh)
        x = r.standard_normal(W.shape[1]).astype(np.float32)
        q8, fr, out = V.run_tb_lanes(codes, act, W, x)
        self.assertTrue(np.array_equal(q8, (codes.astype(np.int64) * act.astype(np.int64)).sum(1)))
        self.assertEqual(q8[0], -2088960)
        ref = V.fp32_lane_ref(W, x)
        self.assertTrue(np.array_equal(fr, f32(ref)))
        w64 = W[1:].astype(np.float64) @ x.astype(np.float64)
        self.assertLess(np.abs(ref[1:] - w64).max() / np.abs(w64).max(), 1e-5)

    # ---------------------------------------------------------------- H3
    def test_h3_vpu_all_ops_and_errors(self):
        r = np.random.default_rng(3)
        N = 4096
        v = np.concatenate([r.standard_normal(1000) * 3, r.uniform(-100, 100, 500), np.exp(r.uniform(-30, 30, 500)),
                            [0, -0., 1e-39, -1e-39, 1e38, -1e38]]).astype(np.float32)
        mem = np.zeros(N, np.uint32)
        mem[:len(v)] = f32(v)
        mem[3000:3005] = f32([0.5, -2, 3.25, 1e-3, 7])
        cmds = [(op, 37, (1500 if op in (8, 9) else 0) + op * 7, 200 + op, 2048 + op * 64, 3000 + op % 5) for op in range(16)]
        cmds += [(5, 506, 1000, 0, 3100, 0), (12, 1006, 0, 0, 4000, 0), (11, 1006, 0, 0, 4001, 0)]
        cmds += [(16, 4, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0), (0, 4, N - 2, 0, 0, 0), (0, 4, 0, N - 1, 0, 0), (13, 4, 0, 0, N, 0),
                 (2, 4, 0, 0, 0, N)]
        exp, want = mem.copy(), []
        for c in cmds:
            try:
                V.vpu_exec(exp, *c)
                want.append((0, V.vpu_cycles(c[0], c[1])))
            except V.VpuError as e:
                want.append((e.args[0], 0))
        V.vpu_exec(exp, 4, 4, 0, 0, N - 4, 0)                          # the testbench's own busy-write command
        got, res, out = V.run_tb_vpu(mem, cmds)
        self.assertEqual(res, want)
        self.assertTrue(np.array_equal(got, exp))
        self.assertIn("ERRCHK busywrite=7", out)
        self.assertIn("ERRCHK addr=8", out)

    def test_h3_accuracy(self):
        r = np.random.default_rng(0)

        def run(op, a):
            n = len(a)
            mem = np.zeros(2 * n, np.uint32)
            mem[:n] = f32(a)
            V.vpu_exec(mem, V.VOP[op], n, 0, 0, n, 0)
            return mem[n:].view(np.float32).astype(np.float64)

        x = np.concatenate([r.uniform(-87, 88, 20000), r.standard_normal(5000) * 3]).astype(np.float32)
        ex = np.exp(x.astype(np.float64))
        ok = ex > 4.7e-38
        self.assertLess((np.abs(run("EXP", x) - ex) / ex)[ok].max() / 2 ** -23, 2.0)
        y = (np.abs(r.standard_normal(20000)) * np.exp(r.uniform(-40, 40, 20000))).astype(np.float32) + np.float32(1e-20)
        self.assertLess((np.abs(run("RSQRT", y) - 1 / np.sqrt(y.astype(np.float64))) * np.sqrt(y.astype(np.float64))).max() / 2 ** -23, 2.0)
        z = (r.standard_normal(20000) * np.exp(r.uniform(-40, 40, 20000))).astype(np.float32)
        self.assertLess((np.abs(run("RECIP", z) - 1 / z.astype(np.float64)) * np.abs(z.astype(np.float64))).max() / 2 ** -23, 2.0)
        s = r.uniform(-90, 90, 20000).astype(np.float32)
        self.assertLess(np.abs(run("SIGMOID", s) - 1 / (1 + np.exp(-s.astype(np.float64)))).max(), 3e-7)

    # ---------------------------------------------------------------- H4 / H5 / H6
    def test_h456_engine_program(self):
        r = np.random.default_rng(5)
        mem = np.zeros(4096, np.uint32)

        def put(a, v):
            mem[a:a + len(v)] = f32(v)
        n, D = 13, 32
        q, K, Vv = r.standard_normal(D), r.standard_normal((n, D)), r.standard_normal((n, D))
        put(0, q), put(100, K.ravel()), put(520, Vv.ravel())
        put(4000, [1 / np.sqrt(D), 1e-5, 1 / 64, 1.0, 2.5])
        x, wn = r.standard_normal(64) * 2, 1 + 0.1 * r.standard_normal(64)
        put(1100, x), put(1200, wn)
        lg, lg2, bias = r.standard_normal(64) * 2, r.standard_normal(16), 0.3 * r.standard_normal(16)
        put(1300, lg), put(1400, lg2), put(1420, bias)
        Y = r.standard_normal((4, 32))
        put(1500, Y.ravel())
        g, u = r.standard_normal(40) * 4, r.standard_normal(40)
        put(1700, g), put(1750, u)
        P = [V.h_ins("ATT", ln=n, a=0, b=100, x0=520, d=1000, x1=D, s=4000),
             V.h_ins("NORM", ln=64, a=1100, b=1200, d=1800, s=4001, x0=4002, x1=1900),
             V.h_ins("ROUTE", sub=8, ln=64, a=1300, d=2000, x0=2010, x1=2100, s=4003),
             V.h_ins("ROUTE", sub=4 | 64, ln=16, a=1400, b=1420, d=2020, x0=2030, x1=2300, s=4004),
             V.h_ins("COMB", sub=4, ln=32, a=1500, b=2020, d=2400),
             V.h_ins("VPU", sub=V.VOP["SILU_MUL"], ln=40, a=1700, b=1750, d=2500),
             V.h_ins("END")]
        exp = mem.copy()
        self.assertEqual(V.seq_exec(exp, P), ("done", 7))
        got, st, _ = V.run_tb_engine(mem, P)
        self.assertEqual((st["err"], st["exec"], st["nonfinite"]), (0, 7, 0))
        self.assertTrue(np.array_equal(got, exp))
        REC["h456_engine_program"] = dict(status="PASS bit-exact vs model", n_instructions=7, cycles=st["cycles"],
                                          vpu_cycles=st.get("vpu_cycles"))
        F = lambda a, k: got[a:a + k].view(np.float32).astype(np.float64)  # noqa: E731
        s = K @ q / np.sqrt(D)
        p = np.exp(s - s.max())
        p /= p.sum()
        self.assertLess(np.abs(F(1000, D) - p @ Vv).max(), 1e-5)
        xn = x / np.sqrt((x ** 2).mean() + 1e-5) * wn
        self.assertLess(np.abs(F(1800, 64) - xn).max() / np.abs(xn).max(), 1e-6)
        pp = np.exp(lg - lg.max())
        pp /= pp.sum()
        sel = np.argsort(-pp, kind="stable")[:8]
        self.assertEqual(got[2010:2018].tolist(), sel.tolist())
        self.assertLess(np.abs(F(2000, 8) - pp[sel] / pp[sel].sum()).max(), 1e-6)
        sg = 1 / (1 + np.exp(-lg2))
        sel2 = np.argsort(-(sg + bias), kind="stable")[:4]
        self.assertEqual(got[2030:2034].tolist(), sel2.tolist())
        self.assertLess(np.abs(F(2020, 4) - sg[sel2] / sg[sel2].sum() * 2.5).max(), 1e-6)
        self.assertLess(np.abs(F(2400, 32) - (F(2020, 4)[:, None] * Y).sum(0)).max(), 1e-5)
        self.assertLess(np.abs(F(2500, 40) - g / (1 + np.exp(-g)) * u).max(), 1e-5)

    def test_h6_errors(self):
        mem = np.zeros(4096, np.uint32)
        for prog, code in (([V.h_ins("VPU", sub=0, ln=4, a=0, b=0, d=0), (9 << 120)], 9),
                           ([V.h_ins("ATT", ln=0, x1=4)], 10), ([V.h_ins("ROUTE", sub=4, ln=1025)], 10),
                           ([V.h_ins("ROUTE", sub=9, ln=8)], 10), ([V.h_ins("ROUTE", sub=32 | 1, ln=8)], 10),
                           ([V.h_ins("COMB", sub=0, ln=4)], 10), ([V.h_ins("COMB", sub=32, ln=4)], 10),
                           ([V.h_ins("VPU", sub=0, ln=8, a=4090)], 3)):
            exp = mem.copy()
            self.assertEqual(V.seq_exec(exp, prog)[0], code)
            got, st, _ = V.run_tb_engine(mem, prog)
            self.assertEqual(st["err"], code, prog)
            self.assertTrue(np.array_equal(got, exp))

    def test_h6_real_vzx_program_vs_c_runtime(self):
        import vz_import as I
        import vz_lib
        from voidc import vzx
        from test_vz import write_tiny_olmoe
        tmp = tempfile.mkdtemp(prefix="vzxh_")
        dd = os.path.join(tmp, "m")
        os.makedirs(dd)
        write_tiny_olmoe(dd)
        base = os.path.join(tmp, "b.vzm")
        I.build(dd, base, "f32", verify=False)
        r = np.random.default_rng(2)
        d, E, k = 64, 16, 4
        ext = {"h.norm": (1 + 0.1 * r.standard_normal(d)).astype(np.float32), "h.bias": (0.2 * r.standard_normal(E)).astype(np.float32)}
        vzm = os.path.join(tmp, "h.vzm")
        I.add_tensors(base, vzm, ext)
        m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=8)
        # (a) NORM + MAP chain
        p = vzx.Program(topk=k)
        x, h, g, o = p.reg("x", d), p.reg("h", d), p.reg("g", d), p.reg("o", d)
        p.in_reg, p.out_reg = x, o
        p.ins("NORM", (h, x), (p.weight("h.norm"), 0, *vzx.Program.dbl(1e-5)))
        p.ins("MAP", (g, h, x), (vzx.MAP_FN["silu_mul"],))
        p.ins("MAP", (o, g, h), (vzx.MAP_FN["add"],))
        p.ins("MAP", (o, o), (vzx.MAP_FN["silu"],))
        p.ins("END")
        prog = p.save(os.path.join(tmp, "a.vzx"))
        xs = (r.standard_normal(d) * 2).astype(np.float32)
        rt = vz_lib.Runtime(prog, m, max_t=1, max_seq=8)
        rt.set_input(x, xs[None])
        ref = rt.run(T=1, pos=0).ravel()
        rt.close()
        t = V.vzx_to_h(prog, vzm)
        self.assertEqual(t["unsupported"], [])
        mem = t["mem"]
        mem[t["reg_addr"][x]:t["reg_addr"][x] + d] = f32(xs)
        exp = mem.copy()
        V.seq_exec(exp, t["prog"])
        got, st, _ = V.run_tb_engine(mem, t["prog"])
        self.assertTrue(np.array_equal(got, exp))
        hw = got[t["reg_addr"][o]:t["reg_addr"][o] + d].view(np.float32)
        self.assertLess(np.abs(hw - ref).max() / np.abs(ref).max(), 1e-6)
        # (b) SROUTE with bias, scale 2.5, renormalised
        p = vzx.Program(topk=k)
        lg, ids, w = p.reg("lg", E), p.reg("ids", k, dtype=vzx.I32), p.reg("w", k)
        p.in_reg, p.out_reg = lg, w
        p.ins("SROUTE", (ids, w, lg), (k, p.weight("h.bias"), 2.5, 1 | 1 << 8 | 1 << 16))
        p.ins("END")
        prog = p.save(os.path.join(tmp, "b.vzx"))
        for trial in range(3):
            ls = (r.standard_normal(E) * 1.5).astype(np.float32)
            rt = vz_lib.Runtime(prog, m, max_t=1, max_seq=8)
            rt.set_input(lg, ls[None])
            ref = rt.run(T=1, pos=0).ravel()
            rt.close()
            t = V.vzx_to_h(prog, vzm)
            mem = t["mem"]
            mem[t["reg_addr"][lg]:t["reg_addr"][lg] + E] = f32(ls)
            exp = mem.copy()
            V.seq_exec(exp, t["prog"])
            got, st, _ = V.run_tb_engine(mem, t["prog"])
            self.assertTrue(np.array_equal(got, exp))
            sg = 1 / (1 + np.exp(-ls.astype(np.float64)))
            sel = np.argsort(-(sg + ext["h.bias"]), kind="stable")[:k]
            self.assertEqual(got[t["reg_addr"][ids]:t["reg_addr"][ids] + k].tolist(), sel.tolist())
            self.assertLess(np.abs(got[t["reg_addr"][w]:t["reg_addr"][w] + k].view(np.float32) - ref).max(), 1e-6)
        # unsupported ops are reported, not silently dropped
        p = vzx.Program(topk=1)
        a, b = p.reg("a", d), p.reg("b", d)
        p.in_reg, p.out_reg = a, b
        p.ins("CLIP", (a,), (5.0,))
        p.ins("MAP", (b, a, a), (vzx.MAP_FN["add"],))
        p.ins("END")
        t = V.vzx_to_h(p.save(os.path.join(tmp, "c.vzx")), vzm)
        self.assertEqual(t["unsupported"], [(0, "CLIP")])
        m.close()

    def test_h5_kimi_scale_routing(self):
        """Kimi K3.1 router geometry: 896 experts, top-16, sigmoid + bias, renormalised, scaled (random logits and
        bias, NOT Kimi weights); RTL ids / weights bit-exact vs the model and equal to an independent selection"""
        r = np.random.default_rng(9)
        E, k = 896, 16
        mem = np.zeros(4096, np.uint32)
        lg, bias = r.standard_normal(E).astype(np.float32), (0.05 * r.standard_normal(E)).astype(np.float32)
        mem[0:E], mem[1000:1000 + E], mem[4000] = f32(lg), f32(bias), f32([2.827])[0]
        P = [V.h_ins("ROUTE", sub=k | 64, ln=E, a=0, b=1000, d=1950, x0=1980, x1=2100, s=4000), V.h_ins("END")]
        exp = mem.copy()
        self.assertEqual(V.seq_exec(exp, P), ("done", 2))
        got, st, _ = V.run_tb_engine(mem, P)
        self.assertEqual(st["err"], 0)
        self.assertTrue(np.array_equal(got, exp))
        sg = 1 / (1 + np.exp(-lg.astype(np.float64)))
        sel = np.argsort(-(sg + bias), kind="stable")[:k]
        self.assertEqual(got[1980:1980 + k].tolist(), sel.tolist())
        w = got[1950:1950 + k].view(np.float32).astype(np.float64)
        self.assertLess(np.abs(w - sg[sel] / sg[sel].sum() * 2.827).max(), 1e-6)
        # engine v1 uses the scalar VPU: the sigmoid alone exceeds 2*E*k cycles. The top-k itself is the streaming
        # parallel version since A3 (vz_moe PTOPK = 1, ~E cycles); its cost is measured in tests/test_rtl_topk.py.
        self.assertGreater(st["vpu_cycles"], 2 * E * k)
        self.assertLess(st["cycles"] - st["vpu_cycles"], 2 * E * k)   # selection no longer pays 2*E*k
        REC["h5_kimi_scale_routing"] = dict(status="PASS bit-exact, ids = independent selection", E=E, k=k,
                                            cycles=st["cycles"], vpu_cycles=st.get("vpu_cycles"), scan_lower_bound=2 * E * k)

    # ---------------------------------------------------------------- H7
    def test_h7_dma(self):
        r = np.random.default_rng(1)
        E = r.integers(0, 2 ** 32, 1 << 16, dtype=np.uint64).astype(np.uint32)
        L = r.integers(0, 2 ** 32, 1 << 12, dtype=np.uint64).astype(np.uint32)
        descs = [(0, 0x1000 - 20, 0, 100), (0, 0x3FFC, 200, 1), (0, 0x5000, 300, 700), (1, 0x9000 - 8, 0, 333),
                 (1, 0x20000 + 4, 1000, 16), (1, 0x20044, 1100, 17), (0, 0x2, 0, 4), (0, 0, 0, 0), (0, 0, 4090, 10),
                 (0, 0xFFFFFFF0, 0, 8), (0, 0x30000, 2000, 64), (1, 0x30070, 0, 40), (1, 0x30100, 0, 64),
                 (0, 0x38000 - 64, 2100, 40)]
        err, dec = (0x30080, 0x30090), (0x38000, 0x38004)
        for seed in (7, 11):
            em, lm = E.copy(), L.copy()
            want = V.dma_model(em, lm, descs, err, dec)
            ge, gl, res, viol, _ = V.run_tb_dma(E, L, descs, err, dec, seed=seed)
            self.assertEqual(viol, 0)
            self.assertEqual([x[:3] for x in res], want)
            self.assertTrue(np.array_equal(ge, em))
            self.assertTrue(np.array_equal(gl, lm))
            REC.setdefault("h7_dma", {})[f"seed{seed}"] = dict(status="PASS", protocol_violations=viol,
                                                               results=[list(x) for x in res])
        self.assertEqual([w[0] for w in want], [0, 0, 0, 0, 0, 0, 1, 2, 5, 6, 3, 3, 0, 4])
        self.assertEqual(want[0], (0, 100, 7))                        # 5 + 6 x 16 + ... : split at the 4 KB boundary

    # ---------------------------------------------------------------- H8
    def test_h8_mesh(self):
        for X, Y, n, bad, inj, ej in ((2, 2, 60, 2, 60, 70), (3, 3, 80, 3, 80, 50), (4, 4, 100, 0, 100, 100), (4, 4, 100, 4, 50, 30)):
            res = V.run_tb_mesh(X, Y, n, seed=X * 10 + n, inj=inj, ej=ej, n_bad=bad)
            self.assertEqual(res["n_errors"], 0, res["errors"])
            self.assertEqual((res["delivered"], res["dropped"]), (res["expected"], res["expected_dropped"]))
            REC.setdefault("h8_mesh", {})[f"{X}x{Y}_n{n}_bad{bad}_inj{inj}_ej{ej}"] = {
                k: res[k] for k in res if k not in ("errors",) and not isinstance(res[k], (list, np.ndarray))}
            if inj == 100 and ej == 100:
                for hops, lat in res["min_latency_by_hops"].items():
                    if hops < X + Y - 3:
                        self.assertEqual(lat, hops + 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
