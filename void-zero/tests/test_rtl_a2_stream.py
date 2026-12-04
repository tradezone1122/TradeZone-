"""A2 gate (docs/FINAL_ROADMAP.md, unchanged): one OLMoE attention head at n = 1024 bit-exact, K/V never fully resident.

tools/vz_a2_stream.py builds the online-softmax program (K/V chunks DMA'd from the AXI image, running max / sum /
output carried between chunks) and rtl/vz_engine2.sv runs it in HDL simulation (Verilator):
  * OLMoE head geometry: D = 128, n = 1024 positions, chunks of C = 128; the data memory has 2**17 = 131,072 words
    and K + V of the head are 262,144 words: they cannot be resident; the engine holds 2 x 16,384 words of chunks;
  * memory after == the device model (tools/vz_a5.py seq2_exec), bit for bit;
  * output vs float64 softmax(q K^T * scale) V: relative error < 1e-5;
  * a ragged length (n = 1000, last chunk 104) and the testbench AXI latency 100 (same bits, more cycles).
HDL-SIM: cycles, no frequency.
"""
import json
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_a5 as A  # noqa: E402
import vz_a2_stream as S2  # noqa: E402

HAVE = A.have_verilator() if hasattr(A, "have_verilator") else True
TMP = tempfile.mkdtemp(prefix="a2s_")
REC = {}


class TestA2Streaming(unittest.TestCase):
    AW, L, DMAX = 17, 16, 256

    @classmethod
    def setUpClass(cls):
        cls.exe = A.compile_engine2(cls.AW, cls.L, cls.DMAX)

    def run_case(self, n, D, C, lat, name, seed):
        rng = np.random.default_rng(seed)
        K = rng.standard_normal((n, D)).astype(np.float32)
        Vv = rng.standard_normal((n, D)).astype(np.float32)
        q = (rng.standard_normal(D) * 0.6).astype(np.float32)
        scale = np.float32(1 / np.sqrt(D))
        img = A.ExtImage()
        ek, ev = img.add(K.tobytes()), img.add(Vv.tobytes())
        ext = os.path.join(TMP, f"{name}.bin")
        img.write(ext)
        extb = A.read_bytes(ext)
        P, data, lay = S2.build(n, D, C, ek, ev)
        N = 1 << self.AW
        self.assertGreater(2 * n * D, N, "K + V of the head exceed the whole data memory")
        mem = np.zeros(N, np.uint32)
        for a, w in data.items():
            mem[a:a + len(w)] = w
        mem[lay["q"]:lay["q"] + D] = q.view(np.uint32)
        mem[lay["scale"]] = scale.view(np.uint32)
        ref = mem.copy()
        ms = A.seq2_exec(ref, P, extb, L=self.L, DMAX=self.DMAX)
        self.assertEqual(ms["err"], "done", ms)
        out, st, _, _ = A.run_tb_engine2(mem, P, ext, AW=self.AW, L=self.L, DMAX=self.DMAX, exe=self.exe, lat=lat)
        self.assertEqual(st["err"], 0, st)
        self.assertTrue(np.array_equal(out, ref), f"{name}: engine != device model "
                                                  f"({int((out != ref).sum())} words)")
        y = out[lay["out"]:lay["out"] + D].view(np.float32).astype(np.float64)
        s = (K.astype(np.float64) @ q.astype(np.float64)) * float(scale)
        p = np.exp(s - s.max())
        r64 = (p / p.sum()) @ Vv.astype(np.float64)
        err = float(np.abs(y - r64).max() / np.abs(r64).max())
        self.assertLess(err, 1e-5)
        REC[name] = dict(n=n, D=D, chunk=C, axi_latency=lat, instructions=len(P), bit_exact_vs_model=True,
                         rel_err_vs_f64=err, cycles=st["cycles"], vpu_cycles=st["vpu_cycles"],
                         dma_cycles=st.get("dma_cycles"), kv_words=2 * n * D, data_memory_words=N,
                         resident_kv_words=2 * C * D, data_words_used=lay["words_used"])
        return st

    def test_olmoe_head_n1024(self):
        self.run_case(1024, 128, 128, 0, "olmoe_head_n1024_C128", 1)

    def test_ragged_and_latency(self):
        self.run_case(1000, 128, 128, 100, "olmoe_head_n1000_C128_lat100", 2)


def tearDownModule():
    if REC:
        os.makedirs(os.path.join(ROOT, "results", "a_items"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "a_items", "a2_stream_results.json"), "w") as f:
            json.dump(dict(label="HDL-SIM (Verilator, rtl/vz_engine2.sv); cycles, no frequency", results=REC), f,
                      indent=1)


if __name__ == "__main__":
    unittest.main()
