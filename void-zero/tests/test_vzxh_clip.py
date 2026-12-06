#!/usr/bin/env python3
"""VZX-H v2 extension: VPU op 20 = CLIP (d = clamp(a, -s, s)), needed by OLMo-1B (clip_qkv). Compatibility plan:
docs/VZXH_COMPAT_CLIP.md. HDL-SIM (Icarus / Verilator) + model checks:

  * semantics: the microprogram == the C runtime's VOP_CLIP rule (y < -c ? -c : y > c ? c : y) bit for bit on every
    non-NaN float32 class (normals, subnormals, +-0, +-inf, values at +-c); NaN behaviour measured and recorded;
  * RTL: rtl/vz_vpu_simd.sv runs op 20 bit-exact vs tools/vz_simd.py at L 4 / 8 / 16, unaligned addresses, odd lengths,
    in-place, with backpressure; cycles == model;
  * compatibility (nothing that worked before changes):
      - microcode ROM: ops 0..15 keep their entry addresses and micro-instructions (the old ROM is a prefix of the new);
      - ops 18, 19, 21..31 still return error 1 on the SIMD VPU; the v1 scalar VPU (rtl/vz_vpu.sv) still rejects
        every op >= 16 including 20 (error 1) — RTL and model;
      - engine2: a VPUD CLIP descriptor and a v1-encoded VPU CLIP instruction run bit-exact vs tools/vz_a5.py.
Results: results/a_items/vzxh_clip.json.        python3 tests/test_vzxh_clip.py
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_a5 as A  # noqa: E402
import vz_simd as S  # noqa: E402
import vz_vpu as V  # noqa: E402

HAVE = shutil.which("iverilog") is not None
REC = {}
CLIP = 20


def c_clip(x, c):
    x = np.asarray(x, np.float32)
    c = np.float32(c)
    return np.where(x < -c, -c, np.where(x > c, c, x)).astype(np.float32)


def values():
    r = np.random.default_rng(11)
    v = np.concatenate([r.standard_normal(3000) * 10, r.uniform(-1e6, 1e6, 500), np.exp(r.uniform(-90, 88, 500)),
                        -np.exp(r.uniform(-90, 88, 500)), [0., -0., np.inf, -np.inf, 1e-45, -1e-45, 1e-39, -1e-39,
                                                           3.4e38, -3.4e38, 8.0, -8.0, 7.9999995, -8.0000005]])
    return v.astype(np.float32)


class TestClipSemantics(unittest.TestCase):
    def test_model_equals_c_runtime_rule(self):
        v = values()
        res = {}
        for c in (8.0, 0.5, 1e-30, 3.0e38, np.inf, 0.0):
            mem = np.zeros(len(v) + 8, np.uint32)
            mem[:len(v)] = v.view(np.uint32)
            mem[len(v)] = np.float32(c).view(np.uint32)
            V.vpu_exec_any(mem, CLIP, len(v), 0, 0, 0, len(v))
            want = c_clip(v, c).view(np.uint32)
            self.assertTrue(np.array_equal(mem[:len(v)], want), f"c={c}")
            res[str(c)] = "bit-exact"
        nan = np.array([np.nan, -np.nan], np.float32)
        mem = np.zeros(4, np.uint32)
        mem[:2] = nan.view(np.uint32)
        mem[2] = np.float32(8).view(np.uint32)
        V.vpu_exec_any(mem, CLIP, 2, 0, 0, 0, 2)
        REC["semantics"] = dict(bound_values=res, n_values=int(len(v)),
                                nan_inputs_hex=[f"{int(u):08X}" for u in nan.view(np.uint32)],
                                nan_outputs=[float(f) for f in mem[:2].view(np.float32)],
                                nan_note="C runtime keeps NaN; the engine returns +-c (total order of FMAX / FMIN). "
                                         "The engine's nonfinite flag is not raised by CLIP itself.")

    def test_rom_prefix_and_error_ops(self):
        rom, entry = V.layout()
        # the ROM of ops 0..15 alone (the pre-extension layout) must be a prefix of the new ROM
        old, oe = [], {}
        for op in sorted(k for k in V.PROGS if k <= 15):
            oe[op] = len(old)
            old += V.PROGS[op][1] + [V.ui("END")]
        self.assertEqual(rom[:len(old)], old)
        self.assertEqual({k: entry[k] for k in oe}, oe)
        self.assertEqual(entry[CLIP], len(old))
        self.assertEqual(oe[5], 34)                        # rtl/vz_moe.sv FSIG checks this entry
        mem = np.zeros(64, np.uint32)
        for op in (18, 19, 23, 25, 31):                    # 21 TANH (A10), 22 RELU (A6) are defined since
            with self.assertRaises(V.VpuError) as e:
                S.simd_exec(mem, op, 4, 0, 0, 8, 0, 16)
            self.assertEqual(e.exception.args[0], 1)
        for op in (16, 17, 18, 20, 31):                    # the v1 scalar VPU decodes ops 0..15 only
            with self.assertRaises(V.VpuError) as e:
                V.vpu_exec(mem, op, 4, 0, 0, 8, 0)
            self.assertEqual(e.exception.args[0], 1)
        # the committed microcode header is the generated one
        tmp = tempfile.mkdtemp(prefix="ucode_")
        p = V.gen_svh(os.path.join(tmp, "u.svh"))
        with open(p) as f1, open(os.path.join(ROOT, "rtl", "vz_vpu_ucode.svh")) as f2:
            self.assertEqual(f1.read(), f2.read())
        shutil.rmtree(tmp, True)
        REC["compat"] = dict(rom_prefix_ops_0_15=True, clip_entry=entry[CLIP], rom_words=len(rom),
                             simd_error1_ops=[18, 19, 23, 25, 31], v1_error1_ops=[16, 17, 18, 20, 31])


@unittest.skipUnless(HAVE, "iverilog not installed")
class TestClipRtl(unittest.TestCase):
    N = 4096

    def cmds(self):
        return [(CLIP, 37, 3, 0, 1200, 4000, 0, 0), (CLIP, 1, 7, 0, 1300, 4001, 0, 0),
                (CLIP, 600, 0, 0, 2000, 4002, 0, 0), (CLIP, 255, 2000, 0, 2000, 4003, 0, 0),   # in place
                (18, 4, 0, 0, 0, 0, 0, 0), (19, 4, 0, 0, 0, 0, 0, 0), (23, 4, 0, 0, 0, 0, 0, 0),   # 21 TANH, 22 RELU defined
                (31, 4, 0, 0, 0, 0, 0, 0), (CLIP, 0, 0, 0, 0, 4000, 0, 0), (CLIP, 8, 0, 0, 0, self.N, 0, 0),
                (CLIP, 8, self.N - 4, 0, 0, 4000, 0, 0), (CLIP, 8, 0, 0, self.N - 4, 4000, 0, 0)]

    def image(self):
        v = values()
        mem = np.zeros(self.N, np.uint32)
        mem[:4000] = v[:4000].view(np.uint32)
        mem[4000:4004] = np.array([8.0, 0.25, 1e-38, np.inf], np.float32).view(np.uint32)
        return mem

    def test_simd_rtl_bit_exact(self):
        res = {}
        for L, stall in ((16, 0), (16, 30), (8, 20), (4, 0)):
            mem = self.image()
            cmds = self.cmds()
            ref, exp = mem.copy(), []
            for c in cmds:
                try:
                    S.simd_exec(ref, *c[:6], L, c[6], c[7])
                    exp.append((0, S.simd_cycles(c[0], c[1], L, c[6])))
                except V.VpuError as e:
                    exp.append((e.args[0], 0))
            out, got, so = S.run_tb_simd(mem, cmds, L=L, stall_pct=stall, seed=5)
            self.assertEqual(got, exp, so[-2000:])
            self.assertEqual([e for e, _ in got], [0, 0, 0, 0, 1, 1, 1, 1, 2, 6, 3, 5])
            self.assertTrue((out[:self.N - 4] == ref[:self.N - 4]).all())
            # and equal to the C runtime's rule, from the memory just before each command
            x = mem.copy()
            for c in cmds[:4]:
                cc = x[c[5]:c[5] + 1].view(np.float32)[0]
                want = c_clip(x[c[2]:c[2] + c[1]].view(np.float32), cc).view(np.uint32)
                S.simd_exec(x, *c[:6], L, 0, 0)
                self.assertTrue(np.array_equal(x[c[4]:c[4] + c[1]], want))
            res[f"L{L}_stall{stall}"] = dict(bit_exact=True, cycles=[cy for _, cy in got])
        REC["simd_rtl"] = res

    def test_v1_scalar_vpu_rtl_rejects(self):
        mem = self.image()
        cmds = [(CLIP, 4, 0, 0, 100, 4000), (16, 4, 0, 0, 100, 4000), (0, 4, 0, 1, 100, 0)]
        got, res, _ = V.run_tb_vpu(mem, cmds)
        self.assertEqual([e for e, _ in res], [1, 1, 0])
        REC["v1_vpu_rtl"] = dict(op20_error=res[0][0], op16_error=res[1][0])


@unittest.skipUnless(shutil.which("verilator") or HAVE, "no HDL simulator")
class TestClipEngine2(unittest.TestCase):
    def test_engine2_vpud_and_v1_encoding(self):
        AW, L, DMAX = 16, 16, 256
        exe = A.compile_engine2(AW, L, DMAX)
        tmp = tempfile.mkdtemp(prefix="clip2_")
        ext = os.path.join(tmp, "ext.bin")
        with open(ext, "wb") as f:
            f.write(np.zeros(64, np.uint32).tobytes())
        mem = np.zeros(1 << AW, np.uint32)
        v = values()
        mem[1000:1000 + 4000] = v[:4000].view(np.uint32)
        mem[90] = np.float32(8.0).view(np.uint32)
        mem[100:108] = [CLIP, 3000, 1000, 0, 20000, 90, 0, 0]        # VPUD descriptor (high addresses)
        P = [A.h2_ins("VPUD", a=100), A.h2_ins("VPU", sub=CLIP, ln=900, a=3000, b=0, d=6000, s=90),
             A.h2_ins("VPU", sub=CLIP, ln=50, a=1000, b=0, d=1000, s=90), A.h2_ins("END")]
        ref = mem.copy()
        m = A.seq2_exec(ref, P, A.read_bytes(ext), L=L, DMAX=DMAX)
        out, st, _, so = A.run_tb_engine2(mem, P, ext, AW=AW, L=L, DMAX=DMAX, exe=exe)
        shutil.rmtree(tmp, True)
        self.assertEqual((m["err"], st["err"]), ("done", 0), so[-1000:])
        self.assertTrue(np.array_equal(out, ref))
        self.assertEqual(st["vpu_cycles"], m["vpu_cycles"])
        self.assertTrue(np.array_equal(out[20000:23000], c_clip(v[:3000], 8.0).view(np.uint32)))
        REC["engine2"] = dict(bit_exact=True, vpu_cycles=st["vpu_cycles"], cycles=st["cycles"])


def tearDownModule():
    p = os.path.join(ROOT, "results", "a_items", "vzxh_clip.json")
    os.makedirs(os.path.dirname(p), exist_ok=True)
    REC["label"] = "MODEL + HDL-SIM (Icarus / Verilator); no hardware"
    with open(p, "w") as f:
        json.dump(REC, f, indent=1)


if __name__ == "__main__":
    unittest.main()
