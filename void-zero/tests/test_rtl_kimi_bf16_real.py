#!/usr/bin/env python3
"""R7: REAL Kimi K3.1 Pro BF16 projection matrices on rtl/vz_engine2.sv (BF16 as four Q4 planes, the existing path of
tests/test_rtl_qmv_bf16.py; no new RTL), HDL-SIM (Verilator), on the REAL captured layer-0 input (capture_paris.npz
kda0.x, the KDA projections' input of the first prompt tokens).

Matrices (pinned checkpoint, BF16, K = 7168): layer 0 self_attn.b_proj [96, 7168] (KDA beta logits) and
self_attn.f_a_proj [128, 7168] (KDA gate low-rank A). For each, tokens 0 and 7:
  * engine memory == device model bit for bit;
  * y vs float64 W x (independent): within the int8 activation-quantisation bound of the QMV path (< 2e-2 of max);
  * b_proj: float64 W x also reproduces the captured CPU beta logits (kda0.beta_logit) - the matrix is the real one.
Labels: HDL-SIM, cycles only. Needs the network (two tensors, 3.2 MB) and verilator; skipped otherwise.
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

CAP = os.path.join(ROOT, "results", "kimi_k31", "capture_paris.npz")
AW, L, DMAX, QACT_AW = 17, 16, 256, 7
REC = {}
NAMES = {"b_proj": "language_model.model.layers.0.self_attn.b_proj.weight",
         "f_a_proj": "language_model.model.layers.0.self_attn.f_a_proj.weight"}


@unittest.skipUnless(shutil.which("verilator") and os.path.exists(CAP), "verilator or capture missing")
class TestKimiBf16Real(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import vz_kimi_hub as H
        try:
            hub = H.KimiHub()
            assert all(hub.T[n]["dtype"] == "BF16" for n in NAMES.values())
            got = hub.get_many(list(NAMES.values()))           # exact BF16 bits -> float32 (vz_kimi_hub.decode_bytes)
            cls.W = {k: np.ascontiguousarray(got[n], np.float32) for k, n in NAMES.items()}
        except Exception as e:                                   # no network: nothing to run, say so
            raise unittest.SkipTest(f"checkpoint not reachable: {e}")
        cls.x = np.load(CAP)["kda0.x"].astype(np.float32)
        cls.beta_logit = np.load(CAP)["kda0.beta_logit"]
        cls.tmp = tempfile.mkdtemp(prefix="kbf16_")
        cls.exe = A.compile_engine2(AW, L, DMAX, QACT_AW=QACT_AW)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(getattr(cls, "tmp", ""), True)
        if REC:
            p = os.path.join(ROOT, "results", "kimi_k31", "bf16_real_hdl.json")
            json.dump(dict(label="HDL-SIM (Verilator) rtl/vz_engine2.sv: REAL Kimi K3.1 Pro BF16 matrices (layer 0) as "
                                 "four Q4 planes, real captured input kda0.x; cycles only", results=REC),
                      open(p, "w"), indent=1)

    def run_one(self, key, W, x, blk):
        M, K = W.shape
        d = A.bf16_q4_planes(W)
        img = A.ExtImage()
        offs = [(img.add(c), img.add(m)) for c, m in d["planes"]]
        ext = os.path.join(self.tmp, f"{key}.bin")
        img.write(ext)
        mem = np.zeros(1 << AW, np.uint32)
        X, Y, T0, PA = 8192, 16384, 24576, 4000
        mem[X:X + K] = x.view(np.uint32)
        mem[PA] = np.float32(d["post"]).view(np.uint32)
        P = A.bf16_program(mem, 100, offs, M, K, X, Y, [T0, T0 + 2048, T0 + 4096], PA, blk=blk) + [A.h2_ins("END")]
        ref = mem.copy()
        ms = A.seq2_exec(ref, P, A.read_bytes(ext), L=L, DMAX=DMAX, QACT_AW=QACT_AW)
        out, st, _, _ = A.run_tb_engine2(mem, P, ext, AW=AW, L=L, DMAX=DMAX, exe=self.exe)
        self.assertEqual(ms["err"], "done", ms)
        self.assertEqual(st["err"], 0, st)
        self.assertTrue(np.array_equal(out, ref), "engine != model")
        y = out[Y:Y + M].view(np.float32).astype(np.float64)
        r = W.astype(np.float64) @ x.astype(np.float64)
        werr = float(np.abs(A.bf16_planes_dequant(d) - W).max() / np.abs(W).max())
        rel = float(np.abs(y - r).max() / np.abs(r).max())
        return y, r, st, d, werr, rel

    def test_real_projections(self):
        for key, blk in (("b_proj", 48), ("f_a_proj", 64)):
            W = self.W[key]
            for t in (0, 7):
                y, r, st, d, werr, rel = self.run_one(f"{key}_{t}", W, self.x[t], blk)
                self.assertLess(rel, 2e-2, (key, t))
                row = dict(shape=list(W.shape), token=t, cycles=st["cycles"], rel_vs_float64=rel, weight_rel_err=werr,
                           inexact_elements=d["inexact"], clamped_groups=d["clamped_groups"], P=d["P"], bit_exact=True)
                if key == "b_proj":
                    cap = self.beta_logit[t].astype(np.float64)
                    row["float64_vs_captured_cpu_beta_logit"] = float(np.abs(r - cap).max() / np.abs(cap).max())
                    self.assertLess(row["float64_vs_captured_cpu_beta_logit"], 1e-4)
                REC[f"{key}_t{t}"] = row


if __name__ == "__main__":
    unittest.main()
