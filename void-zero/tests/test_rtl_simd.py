#!/usr/bin/env python3
"""A1 / A2: SIMD vector unit (rtl/vz_vpu_simd.sv) and descriptor attention engine (rtl/vz_attn2.sv), HDL simulation.

Checks:
  * every command: RTL memory == tools/vz_simd.py model bit-for-bit, error codes and cycle counter == model;
  * element-wise ops are bit-identical to the SCALAR VPU model (same micro-instructions per element);
  * reductions / MV / VM against float64 (independent reference);
  * any operand alignment (no lane alignment required), lane counts 4 / 8 / 16;
  * backpressure: random `stall` cycles do not change any result; cmd_ready holds the command;
  * errors: illegal op, len 0, rows 0, len > DMAX, ranges, write while busy, write address;
  * attention: single head, GQA (4 query heads on one KV head of an interleaved cache), vs float64 (rel < 1e-5).
Results: results/a1a2/rtl_simd_results.json.        python3 tests/test_rtl_simd.py
"""
import json
import os
import shutil
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_simd as S  # noqa: E402
import vz_vpu as V  # noqa: E402

HAVE = shutil.which("iverilog") is not None
REC = {}


def model_run(mem, cmds, L, FP=0):
    ref, exp = mem.copy(), []
    for c in cmds:
        try:
            S.simd_exec(ref, *c[:6], L, c[6], c[7])
            exp.append((0, S.simd_cycles(c[0], c[1], L, c[6], FP=FP)))
        except V.VpuError as e:
            exp.append((e.args[0], 0))
    return ref, exp


def f32(mem, a, n):
    return mem[a:a + n].view(np.float32).astype(np.float64)


@unittest.skipUnless(HAVE, "iverilog not installed")
class TestSimd(unittest.TestCase):
    N = 4096

    def image(self, seed):
        r = np.random.default_rng(seed)
        mem = r.uniform(-2, 2, self.N).astype(np.float32).view(np.uint32)
        mem[3000:3200] = r.uniform(0.1, 4, 200).astype(np.float32).view(np.uint32)   # positive (rsqrt / recip)
        return mem

    def cmds(self, L):
        c = []
        for op in range(16):            # every op, odd lengths and unaligned addresses
            a = 3001 + op if op in (8, 9) else 3 + op * 7
            c.append((op, 37 + op, a, 517 + op * 3, 1200 + op * 60, 2200 + op, 0, 0))   # disjoint outputs
        c.append((S.OP_MV, 40, 100, 300, 2500, 2199, 9, 45))
        c.append((S.OP_VM, 40, 2500, 300, 2600, 0, 9, 45))
        c.append((S.OP_MV, 256, 5, 900, 2700, 2199, 3, 300))          # len = DMAX
        c += [(S.OP_MV, 257, 0, 0, 0, 0, 1, 0), (18, 4, 0, 0, 0, 0, 0, 0), (0, 0, 0, 0, 0, 0, 0, 0),
              (S.OP_VM, 4, 0, 0, 0, 0, 0, 0), (0, 8, 4090, 0, 0, 0, 0, 0), (0, 8, 0, 4090, 0, 0, 0, 0),
              (0, 8, 0, 0, 4090, 0, 0, 0), (2, 8, 0, 0, 0, 4096, 0, 0), (S.OP_MV, 16, 0, 4000, 0, 0, 4, 40)]
        return c

    def check(self, L, stall, FP=0):
        mem = self.image(L)
        cmds = self.cmds(L)
        ref, exp = model_run(mem, cmds, L, FP)
        out, res, so = S.run_tb_simd(mem, cmds, L=L, stall_pct=stall, seed=7, FP=FP)
        self.assertEqual(res, exp, "error codes / cycles")
        self.assertTrue((out[:self.N - 4] == ref[:self.N - 4]).all(), "memory != model")
        self.assertIn("ERRCHK busywrite=7", so)
        self.assertIn("ERRCHK addr=8", so)
        self.assertEqual([e for e, _ in exp[-9:]], [12, 1, 2, 2, 3, 4, 5, 6, 4])
        # element-wise ops == scalar VPU, bit for bit
        sc = mem.copy()
        for op, ln, a, b, d, s, _, _ in cmds[:16]:
            if not V.PROGS[op][2]:
                V.vpu_exec(sc, op, ln, a, b, d, s)
                self.assertTrue((sc[d:d + ln] == out[d:d + ln]).all(), f"op {op} != scalar VPU")
            else:
                V.vpu_exec(sc, op, ln, a, b, d, s)
        # reductions / MV / VM vs float64, each from the memory state just before that command (model replay)
        x = mem.copy()
        errs = {}
        for op, ln, a, b, d, s, rows, stride in cmds[:19]:
            ref64 = None
            if op == 11:
                ref64 = f32(x, a, ln).sum()
            elif op == 12:
                ref64 = f32(x, a, ln).max()
            elif op == 13:
                ref64 = (f32(x, a, ln) * f32(x, b, ln)).sum()
            elif op == 14:
                ref64 = (f32(x, a, ln) ** 2).sum()
            elif op == S.OP_MV:
                q = f32(x, a, ln)
                r64 = np.array([q @ f32(x, b + j * stride, ln) for j in range(rows)]) * float(x[s:s + 1].view(np.float32)[0])
                got = out[d:d + rows].view(np.float32)
                errs[f"MV{ln}"] = float(np.abs(got - r64).max() / np.abs(r64).max())
            elif op == S.OP_VM:
                pw = f32(x, a, rows)
                r64 = sum(pw[j] * f32(x, b + j * stride, ln) for j in range(rows))
                got = out[d:d + ln].view(np.float32)
                errs["VM"] = float(np.abs(got - r64).max() / np.abs(r64).max())
            if ref64 is not None:
                got = float(out[d:d + 1].view(np.float32)[0])
                errs[V.PROGS[op][0]] = abs(got - ref64) / max(abs(ref64), 1.0)
            S.simd_exec(x, op, ln, a, b, d, s, L, rows, stride)
        for k, e in errs.items():
            self.assertLess(e, 1e-5, k)
        REC[f"L{L}_stall{stall}" + ("_fp1" if FP else "")] = dict(commands=len(cmds), bit_exact=True, cycles=[c for _, c in res], rel_err_vs_f64=errs)

    def test_L16(self):
        self.check(16, 0)

    def test_L16_stall(self):
        self.check(16, 30)

    def test_L8_stall(self):
        self.check(8, 20)

    def test_L4(self):
        self.check(4, 0)

    def test_L16_pipelined_fmul(self):
        """A1: FP = 1 (microcode FMUL on rtl/vz_fmul_pipe.sv): same memory bit for bit, cycles = model with FP = 1"""
        self.check(16, 0, FP=1)

    def test_L8_pipelined_fmul_stall(self):
        self.check(8, 25, FP=1)


@unittest.skipUnless(HAVE, "iverilog not installed")
class TestAttn2(unittest.TestCase):
    def run_case(self, n, D, G, kvh, L, AW, stall):
        mem, da, p, (q, K, Vv, sc) = S.attn2_layout(n, D, G, 1 << AW, kv_heads=3, kvh=kvh,
                                                    rng=np.random.default_rng(n * 7 + G))
        ref = mem.copy()
        mcyc = S.attn2_exec(ref, p, L)
        out, st, _ = S.run_tb_attn2(mem, da, L=L, AW=AW, stall_pct=stall)
        self.assertEqual(st["err"], 0)
        self.assertTrue((out == ref).all(), "memory != model")
        self.assertEqual(st["vpu_cycles"], mcyc)
        if stall == 0:
            self.assertEqual(st["cycles"], mcyc + 8 * G + 15, "engine overhead: 13 descriptor reads + check + 1 issue cycle per command")
        o = p["out"]
        f = out[o:o + G * D].view(np.float32).reshape(G, D)
        rel = max(float(np.abs(f[g] - S.attn_ref_f64(q[g], K, Vv, sc)).max() /
                        np.abs(S.attn_ref_f64(q[g], K, Vv, sc)).max()) for g in range(G))
        self.assertLess(rel, 1e-5)
        REC[f"attn_n{n}_D{D}_G{G}_L{L}_stall{stall}"] = dict(cycles=st["cycles"], vpu_cycles=st["vpu_cycles"],
                                                             rel_err_vs_f64=rel, cycles_per_nD=st["cycles"] / (n * D * G))

    def test_single_head(self):
        self.run_case(37, 64, 1, 1, 16, 15, 0)

    def test_gqa_interleaved_cache_stall(self):
        self.run_case(64, 128, 4, 2, 16, 16, 15)

    def test_L8(self):
        self.run_case(50, 64, 2, 1, 8, 15, 0)

    def test_errors(self):
        mem, da, p, _ = S.attn2_layout(8, 16, 1, 1 << 12, kv_heads=1)
        for k, v, e in (("n", 0, 10), ("D", 0, 10), ("G", 300, 10), ("D", 300, 12)):
            m = mem.copy()
            m[da + S.DESC.index(k)] = v
            _, st, _ = S.run_tb_attn2(m, da, L=16, AW=12)
            self.assertEqual(st["err"], e, k)


def tearDownModule():
    if REC:
        os.makedirs(os.path.join(ROOT, "results", "a1a2"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "a1a2", "rtl_simd_results.json"), "w") as f:
            json.dump(dict(label="HDL-SIM (Icarus Verilog); cycles, no clock frequency", results=REC), f, indent=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
