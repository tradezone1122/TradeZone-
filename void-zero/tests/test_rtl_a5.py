#!/usr/bin/env python3
"""A5: QMV unit (rtl/vz_qmv_unit.sv) and the VZX-H v2 sequencer (rtl/vz_engine2.sv), HDL simulation (Icarus).

Checks:
  * QMV unit alone: random Q4G64 matrices (several tile passes, unaligned output, expert-index addressing, activation
    reuse), bit-exact vs the C-runtime arithmetic model (tools/vz_a5.py qmv_model = quant_act + tile epilogue), AXI
    back-pressure (random ARREADY / RVALID gaps), more than one burst outstanding, error codes 1 / 2 / 3;
  * engine2: one program that uses every instruction (VPU, NORM, ATT, ATTD, ROUTE, COMB, QMVD incl. the expert index
    written by ROUTE, DMAD both directions, VPUD with 32-bit addresses and MV), memory == seq2 model bit-for-bit,
    VPU cycle counter == model, DMA writes == model;
  * engine2 errors: each unsupported / invalid instruction halts with its code (nothing is dropped silently):
    9 illegal op, 12 VPUD len > DMAX, 12 host write while running, 13 + qmv_err, 14 DMA window / alignment / DECERR,
    10 ROUTE parameters.
Results: results/a5/rtl_a5_results.json.        python3 tests/test_rtl_a5.py
"""
import json
import os
import shutil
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
HAVE_VL = shutil.which("verilator") is not None
REC = {}
TMP = tempfile.mkdtemp(prefix="a5t_")


def rand_q4(rng, M, K):
    """random device image of a Q4G64 matrix: (codes bytes, meta bytes)"""
    G = K // 64
    codes = rng.integers(0, 16, (M, G, 64))
    packed = (codes[:, :, :32] | (codes[:, :, 32:] << 4)).astype(np.uint8)
    s = rng.uniform(0.002, 0.05, (M, G)).astype(np.float16)
    m = (-rng.uniform(0.01, 0.4, (M, G))).astype(np.float16)
    meta = s.view(np.uint16).astype(np.uint32) | (m.view(np.uint16).astype(np.uint32) << 16)
    return packed.tobytes(), meta.astype("<u4").tobytes()


def f32w(a):
    return np.asarray(a, np.float32).view(np.uint32)


@unittest.skipUnless(HAVE, "iverilog not installed")
class TestQmvUnit(unittest.TestCase):
    def test_random_passes_index_reuse(self):
        rng = np.random.default_rng(5)
        M, K = 72, 256
        mats = [rand_q4(rng, M, K) for _ in range(3)]          # three "experts" of equal size
        img = A.ExtImage()
        coff = [img.add(c) for c, _ in mats]
        moff = [img.add(m) for _, m in mats]
        self.assertEqual(coff[2] - coff[1], coff[1] - coff[0])
        self.assertEqual(moff[2] - moff[1], moff[1] - moff[0])
        cst, mst = coff[1] - coff[0], moff[1] - moff[0]
        ext = os.path.join(TMP, "qmv.bin")
        img.write(ext)
        extb = A.read_bytes(ext)
        mem = np.zeros(1 << 16, np.uint32)
        x = rng.standard_normal(K).astype(np.float32)
        x[7] = 0.0
        mem[1000:1000 + K] = f32w(x)
        mem[50] = 2                                              # expert index
        d = []
        d.append(A.qmv_desc(coff[0], moff[0], M, K, 1000, 2001, blk=32))              # 3 passes (32, 32, 8)
        d.append(A.qmv_desc(coff[0], moff[0], M, K, 1000, 3003, idx=50, cstride=cst, mstride=mst, reuse=1, blk=48))
        d.append(A.qmv_desc(coff[0], moff[0], M, K, 1000, 4005, idx=50, cstride=cst, mstride=mst, blk=M + 8))
        da = [100, 120, 140]
        for a, w in zip(da, d):
            mem[a:a + 11] = np.array(w, np.uint32)
        ref = mem.copy()
        stq = {}
        for a in da:
            A.qmv_exec(ref, extb, a, stq)
        for gap in (0, 35):
            out, res, _ = A.run_tb_qmv(mem, da, ext, gap=gap)
            self.assertEqual([r["err"] for r in res], [0, 0, 0])
            self.assertTrue((out == ref).all(), f"QMV unit != model (gap {gap})")
            self.assertGreaterEqual(max(r["max_outstanding"] for r in res), 2)
            REC[f"qmv_unit_gap{gap}"] = dict(bit_exact=True, runs=res)
        # expert 2 really used: differs from expert 0
        self.assertFalse((ref[3003:3003 + M] == ref[2001:2001 + M]).all())

    def test_long_burst_stream(self):
        """regression: 512+ beats left in one phase (codes 64 x 32 groups = 2048 beats, meta 256 beats). Before the
        fix 9'(ar_left) wrapped to 0 -> ARLEN 255 across 4 KB and a hang (found by the OLMoE layer run)."""
        rng = np.random.default_rng(9)
        M, K = 64, 2048
        c, m = rand_q4(rng, M, K)
        img = A.ExtImage()
        co, mo = img.add(c), img.add(m)
        ext = os.path.join(TMP, "qmv_long.bin")
        img.write(ext)
        extb = A.read_bytes(ext)
        mem = np.zeros(1 << 16, np.uint32)
        mem[1000:1000 + K] = f32w(rng.standard_normal(K).astype(np.float32))
        mem[100:111] = np.array(A.qmv_desc(co, mo, M, K, 1000, 5000, blk=M), np.uint32)
        ref = mem.copy()
        A.qmv_exec(ref, extb, 100, {})
        out, res, _ = A.run_tb_qmv(mem, [100], ext)
        self.assertEqual([r["err"] for r in res], [0])
        self.assertTrue((out == ref).all(), "QMV unit != model (long stream)")
        self.assertLessEqual(max(r["max_outstanding"] for r in res), 4)
        self.assertEqual(res[0]["beats"], M * K // 64 + M * K // 64 // 8)
        REC["qmv_unit_long_stream_regression"] = dict(bit_exact=True, runs=res)

    def test_errors(self):
        rng = np.random.default_rng(6)
        img = A.ExtImage()
        c, m = rand_q4(rng, 16, 64)
        co, mo = img.add(c), img.add(m)
        ext = os.path.join(TMP, "qmve.bin")
        img.write(ext)
        mem = np.zeros(1 << 16, np.uint32)
        cases = [(A.qmv_desc(co, mo, 16, 100, 0, 500), 1),                 # K not a multiple of 64
                 (A.qmv_desc(co, mo, 16, 64, 0, 500, blk=8), 1),           # blk not a multiple of LANES
                 (A.qmv_desc(co + 4, mo, 16, 64, 0, 500), 2),              # codes not 32 B aligned
                 (A.qmv_desc(co + (1 << 20), mo, 16, 64, 0, 500), 3)]      # beyond the image: DECERR
        da = []
        for i, (w, _) in enumerate(cases):
            mem[200 + 16 * i:200 + 16 * i + 11] = np.array(w, np.uint32)
            da.append(200 + 16 * i)
        _, res, _ = A.run_tb_qmv(mem, da, ext)
        self.assertEqual([r["err"] for r in res], [e for _, e in cases])
        REC["qmv_unit_errors"] = [r["err"] for r in res]


@unittest.skipUnless(HAVE_VL or HAVE, "no HDL simulator")
class TestEngine2(unittest.TestCase):
    AW, L, DMAX = 17, 16, 256

    @classmethod
    def setUpClass(cls):
        cls.exe = A.compile_engine2(cls.AW, cls.L, cls.DMAX)
        rng = np.random.default_rng(11)
        img = A.ExtImage()
        cls.E, cls.M, cls.K = 4, 48, 128
        mats = [rand_q4(rng, cls.M, cls.K) for _ in range(cls.E)]
        coff = [img.add(c) for c, _ in mats]
        moff = [img.add(m) for _, m in mats]
        cls.wq = rand_q4(rng, 64, cls.K)
        cls.wq_off = (img.add(cls.wq[0]), img.add(cls.wq[1]))
        cls.coff, cls.moff = coff, moff
        cls.cst, cls.mst = coff[1] - coff[0], moff[1] - moff[0]
        cls.f32 = rng.standard_normal(600).astype(np.float32)
        cls.f32_off = img.add(cls.f32.tobytes())
        cls.ext = os.path.join(TMP, "eng.bin")
        img.write(cls.ext)
        cls.extb = A.read_bytes(cls.ext)

    def run_both(self, mem, prog, **kw):
        ref = mem.copy()
        m = A.seq2_exec(ref, prog, self.extb, L=self.L, DMAX=self.DMAX)
        out, st, wr, so = A.run_tb_engine2(mem, prog, self.ext, AW=self.AW, L=self.L, DMAX=self.DMAX, exe=self.exe, **kw)
        return ref, m, out, st, wr, so

    def test_dma_multi_outstanding_in_engine(self):
        """A4: the engine's DMAD uses rtl/vz_dma_mo.sv (4 read bursts outstanding). 2,048 words from external memory
        with a 100-cycle memory latency (testbench model, +LAT): memory == model, and the cycles beat the bound of a
        one-burst-at-a-time DMA (bursts x (latency + 16 beats)). HDL-SIM; the latency is a model, not a measurement."""
        N = 1 << self.AW
        res = {}
        for lat in (0, 100):
            mem = np.zeros(N, np.uint32)
            mem[100:104] = [0, 0, 4096, 2048]                 # image start: codes / meta bytes as data
            P = [A.h2_ins("DMAD", a=100), A.h2_ins("END")]
            ref, m, out, st, _, _ = self.run_both(mem, P, lat=lat)
            self.assertEqual(st["err"], 0)
            self.assertTrue(np.array_equal(out, ref))
            res[lat] = st["cycles"]
        bursts = 2048 // 16
        one_outstanding_bound = bursts * (100 + 16)
        self.assertLess(res[100], one_outstanding_bound // 2)
        REC["engine2_dmad_latency"] = dict(words=2048, cycles_lat0=res[0], cycles_lat100=res[100],
                                           one_outstanding_lower_bound_lat100=one_outstanding_bound)

    def test_dmad_indexed_gather(self):
        """Indexed DMAD (word 0 bit 1): ext = word1 + mem[word4] * word5. This is the embedding gather of a full model
        (the token id is read from device memory, not known when the program is built). Three different row numbers,
        engine == model, and the rows land where the image says. An index word beyond memory halts with error 15."""
        N = 1 << self.AW
        ext = np.frombuffer(open(self.ext, "rb").read(), np.uint32)
        row_words = 64
        res = []
        for row in (0, 3, 17):
            mem = np.zeros(N, np.uint32)
            mem[100:106] = [2, 0, 2000, row_words, 120, row_words * 4]
            mem[120] = row
            P = [A.h2_ins("DMAD", a=100), A.h2_ins("END")]
            ref, m, out, st, _, _ = self.run_both(mem, P)
            self.assertEqual(st["err"], 0)
            self.assertTrue(np.array_equal(out, ref))
            self.assertTrue(np.array_equal(out[2000:2000 + row_words], ext[row * row_words:(row + 1) * row_words]))
            res.append(dict(row=row, cycles=st["cycles"]))
        mem = np.zeros(N, np.uint32)
        mem[100:106] = [2, 0, 2000, row_words, N + 5, row_words * 4]
        P = [A.h2_ins("DMAD", a=100), A.h2_ins("END")]
        ref, m, out, st, _, _ = self.run_both(mem, P)
        self.assertEqual(m["err"], 15)
        self.assertEqual(st["err"], 15)
        REC["engine2_dmad_indexed"] = dict(row_words=row_words, runs=res, out_of_range_err=15)

    def test_full_program(self):
        rng = np.random.default_rng(12)
        N = 1 << self.AW
        mem = np.zeros(N, np.uint32)
        D, K = 32, self.K
        P = []
        x = 100
        mem[x:x + K] = f32w(rng.standard_normal(K))
        nw, eps, invk, one = 300, 299, 298, 297
        mem[nw:nw + K] = f32w(rng.uniform(0.5, 1.5, K))
        mem[eps], mem[invk], mem[one] = f32w(1e-5), f32w(1.0 / K), f32w(1.0)
        xn, scr = 500, 700
        P.append(A.h2_ins("NORM", ln=K, a=x, b=nw, d=xn, s=eps, x0=invk, x1=scr))
        # QMVD: router-like 64 x K -> logits; descriptor at 800
        lg = 1000
        mem[800:811] = A.qmv_desc(self.wq_off[0], self.wq_off[1], 64, K, xn, lg, blk=32)
        P.append(A.h2_ins("QMVD", a=800))
        # ROUTE over the first E logits, k = 2, no renorm -> weights 1100, ids 1110
        P.append(A.h2_ins("ROUTE", sub=2 | (1 << 7), ln=self.E, a=lg, b=0, d=1100, s=one, x0=1110, x1=1120))
        # two experts through the index the ROUTE wrote (second one re-uses the quantised activations)
        Y = 1200
        for j in range(2):
            da = 820 + 12 * j
            mem[da:da + 11] = A.qmv_desc(self.coff[0], self.moff[0], self.M, K, xn, Y + j * self.M, idx=1110 + j,
                                         cstride=self.cst, mstride=self.mst, reuse=j, blk=self.M)
            P.append(A.h2_ins("QMVD", a=da))
        P.append(A.h2_ins("COMB", sub=2, ln=self.M, a=Y, b=1100, d=1400))
        P.append(A.h2_ins("VPU", sub=V.VOP["ADD"], ln=self.M, a=1400, b=x, d=1450))
        # DMAD: 600 fp32 words from external memory to local 0x1FF00 - 300 .. crossing no 64 K boundary
        hi = 0x10000 + 0xFC00
        mem[860:864] = [0, self.f32_off, hi, 600]
        P.append(A.h2_ins("DMAD", a=860))
        # VPUD MV with 32-bit addresses: 5 rows of 40 from the DMA'd block, scaled by `one`
        mem[870:878] = [S.OP_MV, 40, hi, hi + 50, 0x1C000, one, 5, 41]
        P.append(A.h2_ins("VPUD", a=870))
        # ATTD: G = 2 query heads over an interleaved cache of 2 KV heads (kv head 1), n = 13, D = 32, cache above 64 K
        n, kvh = 13, 2
        kb = 0x18000
        mem[kb:kb + 2 * n * kvh * D] = f32w(rng.standard_normal(2 * n * kvh * D))
        qa, oa, sc, sca = 2000, 2100, 2200, 2190
        mem[qa:qa + 2 * D] = f32w(rng.standard_normal(2 * D) * 0.5)
        mem[sca] = f32w(1 / np.sqrt(D))
        desc = [qa, kb + D, kb + n * kvh * D + D, n, D, oa, sca, sc, 2, kvh * D, D, D]
        mem[880:892] = desc
        P.append(A.h2_ins("ATTD", a=880))
        # old ATT (16-bit, H4) on the same q head 0, K / V copied contiguous at 2400 / 2900
        P.append(A.h2_ins("ATT", ln=4, a=qa, b=1450, x0=1450, d=3000, s=sca, x1=D))
        # DMAD write: 50 words local -> external
        mem[900:904] = [1, 0x40000, 1400, 50]
        P.append(A.h2_ins("DMAD", a=900))
        P.append(A.h2_ins("END"))
        ref, m, out, st, wr, so = self.run_both(mem, P)
        self.assertEqual(m["err"], "done")
        self.assertEqual(st["err"], 0, so[-2000:])
        self.assertEqual(st["exec"], m["exec"])
        self.assertTrue((out == ref).all(), f"engine2 memory != seq2 model at {np.nonzero(out != ref)[0][:10]}")
        self.assertEqual(st["vpu_cycles"], m["vpu_cycles"])
        self.assertEqual(wr, m["dma_writes"])
        self.assertGreaterEqual(st["max_outstanding"], 2)
        ids = [int(v) for v in ref[1110:1112]]
        REC["engine2_program"] = dict(instructions=len(P), bit_exact=True, route_ids=ids, status=st,
                                      model_vpu_cycles=m["vpu_cycles"], qmv_bytes=m["qmv_bytes"])

    def test_errors(self):
        N = 1 << self.AW
        base = np.zeros(N, np.uint32)
        base[10:14] = f32w([1, 2, 3, 4])
        cases = []
        cases.append(("illegal op 10", [(10 << 120), A.h2_ins("END")], {}, (9, 0, 0)))
        cases.append(("illegal op 255", [(255 << 120)], {}, (9, 0, 0)))
        m = base.copy()
        m[100:108] = [0, 300, 10, 10, 500, 0, 0, 0]                    # VPUD ADD len 300 > DMAX? (elementwise: no)
        m[120:128] = [S.OP_MV, 300, 10, 10, 500, 0, 1, 0]             # MV len 300 > DMAX -> 12
        cases.append(("VPUD MV len > DMAX", [A.h2_ins("VPUD", a=120), A.h2_ins("END")], {}, (12, 0, 0)))
        m2 = base.copy()
        m2[200:211] = A.qmv_desc(self.wq_off[0], self.wq_off[1], 64, 100, 10, 500)
        cases.append(("QMVD bad K", [A.h2_ins("QMVD", a=200), A.h2_ins("END")], {}, (13, 1, 0)))
        m3 = base.copy()
        m3[220:224] = [0, self.f32_off, 0xFFF0, 32]                     # crosses 64 K words
        cases.append(("DMAD crosses 64K", [A.h2_ins("DMAD", a=220), A.h2_ins("END")], {}, (14, 0, 0)))
        m4 = base.copy()
        m4[230:234] = [0, self.f32_off + 2, 4000, 8]
        cases.append(("DMAD unaligned", [A.h2_ins("DMAD", a=230), A.h2_ins("END")], {}, (14, 0, 1)))
        m5 = base.copy()
        m5[240:244] = [0, len(self.extb) - 8, 4000, 8]
        cases.append(("DMAD DECERR", [A.h2_ins("DMAD", a=240), A.h2_ins("END")], {}, (14, 0, 4)))
        cases.append(("ROUTE E=0", [A.h2_ins("ROUTE", sub=2, ln=0), A.h2_ins("END")], {}, (10, 0, 0)))
        long = [A.h2_ins("VPU", sub=V.VOP["ADD"], ln=200, a=0, b=0, d=1000)] * 4 + [A.h2_ins("END")]
        cases.append(("host write while running", long, dict(hwe_at=40), (12, 0, 0)))
        mems = [base, base, m, m2, m3, m4, m5, base, base]
        res = {}
        for (name, prog, kw, want), mm in zip(cases, mems):
            _, mres, out, st, _, so = self.run_both(mm, prog, nload=4096, ndump=16, **kw)
            got = (st["err"], st["qmv_err"], st["dma_err"])
            self.assertEqual(got, want, name)
            if not kw:
                self.assertEqual((mres["err"], mres["qmv_err"], mres["dma_err"]), want, name + " (model)")
            res[name] = dict(err=st["err"], qmv_err=st["qmv_err"], dma_err=st["dma_err"], pc=st["pc"])
        REC["engine2_errors"] = res


def tearDownModule():
    if REC:
        os.makedirs(os.path.join(ROOT, "results", "a5"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "a5", "rtl_a5_results.json"), "w") as f:
            json.dump(dict(label="HDL-SIM (Icarus Verilog); cycles, no clock frequency", results=REC), f, indent=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
