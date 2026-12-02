#!/usr/bin/env python3
"""H1.6: VZ_BK_FPGA runtime backend with the MOCK device (src/vz_fpga.c). The mock is a SOFTWARE MODEL of
rtl/vz_axi_tile.sv — these tests verify the backend's protocol, chunking, error handling and CPU fallback, NOT
hardware. The real-device acceptance test (a board) is BLOCKED (tools/run_tests.py).

* discovery: no real device on this machine; a real path is refused; backend_info(fpga).available stays False.
* register level (load / submit / wait / readback): bit-exact vs tools/vz_hdl.py epilogue_ref (which the RTL tile
  matches bit-exactly in HDL simulation); tile error codes 2 / 3 / 4 / 5 / 6 / 7; protocol misuse.
* vz_fdev_qmv with a tiny geometry (many chunks) and on a real OLMoE matrix: bit-exact vs epilogue_ref and vs the C
  reference; within float rounding of the CPU kernel.
* whole Qwen2.5-0.5B VZX program on the FPGA backend: every offloadable Q4 VQMV row offloaded (ffn_down, K = 4864,
  does not fit the 64-group activation buffer and runs on the CPU by design), greedy tokens identical to the CPU run;
  injected device error / hang / device loss -> CPU fallback per row, and with every row falling back the logits are
  bit-identical to the CPU run.
* OLMoE: expert VQMVs from 4 threads (VDSP regions) through one device: serialised, no device error.
* Why the logits are not bit-identical with the device: each VQMV row agrees with the CPU kernel to ~1e-7 (summation
  order), but the next instruction re-quantises its input to int8 per 64-group; a 1e-7 change can flip one lrintf
  rounding, a full int8 step. Model-level deviation is therefore at activation-quantisation scale (measured ~1-5 %
  relative on logits), and the tests require identical greedy tokens, not identical logits.

    python3 tests/test_fpga_backend.py
"""
import ctypes as C
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_hdl  # noqa: E402
import vz_lib  # noqa: E402

QWEN = "/home/user/models/vzm/qwen2.5-0.5b-q4.vzm"
OLMOE = "/home/user/models/vzm/olmoe-1b-7b-q4.vzm"
GROUP = 64


class Tensor(C.Structure):
    _fields_ = [("dtype", C.c_int), ("M", C.c_int), ("K", C.c_int), ("w", C.c_void_p), ("scale", C.c_void_p),
                ("mins", C.c_void_p)]


def make_q4(rng, M, K):
    """random Q4G64 blob in the VZM layout (codes, then f16 scales, then f16 mins, each 64-byte padded)"""
    G = K // GROUP
    pad = lambda n: (n + 63) // 64 * 64  # noqa: E731
    codes = rng.integers(0, 16, (M, G, GROUP), dtype=np.uint8)
    packed = (codes[:, :, :32] | (codes[:, :, 32:] << 4)).astype(np.uint8)
    s = (rng.uniform(0.5, 2, (M, G)) * 2.0 ** rng.integers(-12, -4, (M, G))).astype(np.float16)
    m = (-rng.uniform(0, 8, (M, G)) * s.astype(np.float32)).astype(np.float16)
    blob = np.zeros(pad(M * K // 2) + 2 * pad(M * G * 2), np.uint8)
    blob[:M * K // 2] = packed.reshape(-1)
    blob[pad(M * K // 2):pad(M * K // 2) + M * G * 2] = s.view(np.uint8).reshape(-1)
    o = pad(M * K // 2) + pad(M * G * 2)
    blob[o:o + M * G * 2] = m.view(np.uint8).reshape(-1)
    return blob


def tensor(blob, M, K):
    t = Tensor()
    assert vz_lib.lib().vz_tensor_from_blob(C.byref(t), 2, blob.ctypes.data_as(C.c_void_p), M, K) == 0
    return t


def ref_epilogue(blob, M, K, x):
    """Python bit-exact reference (tools/vz_hdl.py: quant_act + integer dots + epilogue_ref)"""
    _, codes, s, m = vz_hdl.q4_unpack(bytes(blob), M, K)
    xq, sx, xs = vz_hdl.quant_act(x)
    dots, _ = vz_hdl.expected_dots(codes, xq, M, K // GROUP)
    return vz_hdl.epilogue_ref(dots, s, m, sx, xs)


def f32(a):
    return np.ascontiguousarray(a, np.float32)


class TestDiscovery(unittest.TestCase):
    def test_no_real_device_and_refusal(self):
        self.assertEqual(vz_lib.FpgaDevice.discover(), [])
        self.assertFalse(vz_lib.Runtime.backend_info(2)["available"])
        self.assertEqual(vz_lib.Runtime.backend_info(2)["caps"], ["QMV"])
        with self.assertRaisesRegex(RuntimeError, "no driver"):
            vz_lib.FpgaDevice("/dev/vz_fpga0")

    def test_mock_is_labelled(self):
        d = vz_lib.FpgaDevice("mock")
        self.addCleanup(d.close)
        c = d.caps()
        self.assertEqual(c["is_mock"], 1)
        self.assertIn("MOCK", c["name"])
        self.assertIn("not hardware", c["name"])
        self.assertEqual((c["lanes"], c["bank_words"], c["act_groups"], c["out_words"], c["epi"]), (4, 2048, 64, 1024, 2))
        with self.assertRaises(RuntimeError):
            vz_lib.FpgaDevice("mock:lanes=3")


class TestRegisterLevel(unittest.TestCase):
    def setUp(self):
        self.L = vz_lib.lib()
        self.d = vz_lib.FpgaDevice("mock")
        self.addCleanup(self.d.close)

    def test_load_submit_wait_readback_bit_exact(self):
        rng = np.random.default_rng(1)
        M, K = 13, 5 * GROUP
        G = K // GROUP
        blob = make_q4(rng, M, K)
        x = f32(rng.standard_normal(K))
        y_ref = ref_epilogue(blob, M, K, x)
        packed, _, s, m = vz_hdl.q4_unpack(bytes(blob), M, K)
        xq, sx, xs = vz_hdl.quant_act(x)
        sb = s.astype(np.float16).view(np.uint16)
        mb = m.astype(np.float16).view(np.uint16)
        p = self.d.ptr
        for g in range(G):
            a = np.ascontiguousarray(xq[g], np.int8)               # quant_act: xq is [G, 64]
            self.assertEqual(self.L.vz_fdev_load(p, 0, 1, g, a.ctypes.data, 64), 0)
            am = f32([sx[g], xs[g]])
            self.assertEqual(self.L.vz_fdev_load(p, 1, 1, g, am.ctypes.data, 8), 0)
        for r in range(M):
            for g in range(G):
                addr = ((r % 4) << 11) | ((r // 4) * G + g)
                w = np.ascontiguousarray(packed[r, g])
                self.assertEqual(self.L.vz_fdev_load(p, 0, 0, addr, w.ctypes.data, 32), 0)
                meta = np.array([int(sb[r, g]) | (int(mb[r, g]) << 16)], np.uint32)
                self.assertEqual(self.L.vz_fdev_load(p, 1, 0, addr, meta.ctypes.data, 4), 0)
        self.assertEqual(self.L.vz_fdev_submit(p, 0, M, G), 0)
        # write while busy -> tile error 6 (sticky), reported by wait
        self.assertEqual(self.L.vz_fdev_load(p, 0, 1, 0, xq.ctypes.data, 64), -5)
        te, cyc = C.c_uint32(), C.c_uint32()
        self.assertEqual(self.L.vz_fdev_wait(p, 100, C.byref(te), C.byref(cyc)), -5)
        self.assertEqual(te.value, 6)
        self.assertEqual(cyc.value, 2 * 3 * G + 12)          # ceil(ceil(13/4)/3)*3*G + 12: the HDL-simulation formula
        out = np.zeros(4 * 4, np.uint32)
        for lane in range(4):
            self.assertEqual(self.L.vz_fdev_readback(p, lane << 10, 4, out[lane * 4:].ctypes.data), 0)
        got = np.array([out[(r % 4) * 4 + r // 4] for r in range(M)], np.uint32)
        np.testing.assert_array_equal(got, y_ref.view(np.uint32))

    def test_tile_error_codes_and_misuse(self):
        p, L = self.d.ptr, self.L
        buf = np.zeros(64, np.uint8)
        self.assertEqual(L.vz_fdev_submit(p, 0, 0, 1), -5)                 # 2: zero rows
        self.assertEqual(L.vz_fdev_submit(p, 0, 4, 65), -5)                # 3: groups > activation buffer
        self.assertEqual(L.vz_fdev_submit(p, 2047, 8, 2), -5)              # 4: weight window outside the bank
        self.assertEqual(L.vz_fdev_submit(p, 0, 4 * 1024 + 1, 1), -5)      # 5: rows exceed the result buffer
        self.assertEqual(L.vz_fdev_load(p, 0, 0, 4 * 2048, buf.ctypes.data, 32), -5)   # 7: bank address
        self.assertEqual(L.vz_fdev_load(p, 0, 1, 64, buf.ctypes.data, 64), -5)         # 7: activation address
        self.assertEqual(L.vz_fdev_load(p, 0, 0, 0, buf.ctypes.data, 31), -1)          # wrong beat size
        self.assertEqual(L.vz_fdev_wait(p, 10, None, None), -1)            # wait without a command
        self.assertEqual(self.d.stats()["tile_errors"], 4)


class TestQmv(unittest.TestCase):
    def test_chunked_bit_exact(self):
        rng = np.random.default_rng(2)
        M, K = 301, 10 * GROUP
        blob = make_q4(rng, M, K)
        t = tensor(blob, M, K)
        x = f32(rng.standard_normal(K))
        d = vz_lib.FpgaDevice("mock:bank_aw=6,out_aw=4")                 # 64 words / lane: 6 row blocks per chunk
        self.addCleanup(d.close)
        y = np.zeros(M, np.float32)
        self.assertEqual(vz_lib.lib().vz_fdev_qmv(d.ptr, C.byref(t), x.ctypes.data, y.ctypes.data, 1000), 0)
        y_c = np.zeros(M, np.float32)
        self.assertEqual(vz_lib.lib().vz_fpga_qmv_ref(C.byref(t), x.ctypes.data, y_c.ctypes.data), 0)
        y_py = ref_epilogue(blob, M, K, x)
        np.testing.assert_array_equal(y.view(np.uint32), y_py.view(np.uint32))
        np.testing.assert_array_equal(y_c.view(np.uint32), y_py.view(np.uint32))
        self.assertEqual(d.stats()["qmv_chunks"], -(-M // 24))
        y_cpu = np.zeros(M, np.float32)
        vz_lib.lib().vz_matmul_blob(2, blob.tobytes(), M, K,
                                    x.ctypes.data_as(C.POINTER(C.c_float)), 1, y_cpu.ctypes.data_as(C.POINTER(C.c_float)))
        self.assertLess(np.linalg.norm(y - y_cpu) / np.linalg.norm(y_cpu), 1e-5)

    def test_unsupported_shapes_refused(self):
        rng = np.random.default_rng(3)
        blob = make_q4(rng, 8, 65 * GROUP)                                  # K > 64 groups: does not fit the tile
        t = tensor(blob, 8, 65 * GROUP)
        d = vz_lib.FpgaDevice("mock")
        self.addCleanup(d.close)
        x = f32(rng.standard_normal(65 * GROUP))
        y = np.full(8, 7.0, np.float32)
        self.assertEqual(vz_lib.lib().vz_fdev_qmv(d.ptr, C.byref(t), x.ctypes.data, y.ctypes.data, 100), -6)
        self.assertTrue((y == 7.0).all())                                   # untouched on error

    def test_threads_share_one_device(self):
        import threading
        rng = np.random.default_rng(4)
        M, K = 200, 8 * GROUP
        blob = make_q4(rng, M, K)
        t = tensor(blob, M, K)
        d = vz_lib.FpgaDevice("mock:bank_aw=7")
        self.addCleanup(d.close)
        xs = [f32(rng.standard_normal(K)) for _ in range(8)]
        ys = [np.zeros(M, np.float32) for _ in range(8)]
        rcs = [None] * 8

        def work(i):
            for _ in range(5):
                rcs[i] = vz_lib.lib().vz_fdev_qmv(d.ptr, C.byref(t), xs[i].ctypes.data, ys[i].ctypes.data, 1000)
                if rcs[i]:
                    return
        th = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        [x.start() for x in th]
        [x.join() for x in th]
        self.assertEqual(rcs, [0] * 8)
        for i in range(8):
            np.testing.assert_array_equal(ys[i].view(np.uint32), ref_epilogue(blob, M, K, xs[i]).view(np.uint32))
        self.assertEqual(d.stats()["tile_errors"], 0)

    @unittest.skipUnless(os.path.exists(OLMOE), "OLMoE model file not present")
    def test_real_olmoe_matrix(self):
        blob, M, K = vz_hdl.load_tensor(OLMOE, "blk.3.wq")
        b = np.frombuffer(blob, np.uint8).copy()
        t = tensor(b, M, K)
        x = f32(vz_hdl.real_activation(OLMOE, "blk.3.wq")[-K:])
        d = vz_lib.FpgaDevice("mock")
        self.addCleanup(d.close)
        y = np.zeros(M, np.float32)
        self.assertEqual(vz_lib.lib().vz_fdev_qmv(d.ptr, C.byref(t), x.ctypes.data, y.ctypes.data, 5000), 0)
        np.testing.assert_array_equal(y.view(np.uint32), ref_epilogue(b, M, K, x).view(np.uint32))
        y_cpu = vz_hdl.engine_ref(bytes(blob), M, K, x, M)
        self.assertLess(np.linalg.norm(y - y_cpu) / np.linalg.norm(y_cpu), 1e-5)


@unittest.skipUnless(os.path.exists(QWEN), "Qwen model file not present")
class TestRuntimeBackend(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from voidc.voidc import compile_source
        cls.tmp = tempfile.mkdtemp(prefix="vzfpga_")
        cls.q = os.path.join(cls.tmp, "q.vzx")
        compile_source(open(os.path.join(ROOT, "lang", "qwen2.void")).read(), cls.q, model_override=QWEN)
        cls.ids = np.load("/home/user/models/data/qwen_eval.npy")[:6].tolist()
        cls.m = vz_lib.Model(QWEN, mode=vz_lib.MODE_RAM, max_seq=32)
        cls.cpu = cls.decode(None, 4)

    @classmethod
    def tearDownClass(cls):
        cls.m.close()

    @classmethod
    def decode(cls, spec, n_new, timeout_ms=0):
        """prefill + greedy decode; returns (tokens, list of logits, fpga stats, device stats)"""
        rt = vz_lib.Runtime(cls.q, cls.m, max_t=8, max_seq=32)
        dev = None
        try:
            if spec:
                dev = vz_lib.FpgaDevice(spec)
                rt.set_backend("fpga", fdev=dev)
                if timeout_ms:
                    rt.fpga_stats(timeout_ms)
            lg = rt.run(cls.ids, pos=0)
            toks, logits, pos = [], [lg[-1].copy()], len(cls.ids)
            for _ in range(n_new):
                tok = int(np.argmax(logits[-1]))
                toks.append(tok)
                lg = rt.run([tok], pos=pos)
                logits.append(lg[-1].copy())
                pos += 1
            return toks, logits, rt.fpga_stats(), dev.stats() if dev else None
        finally:
            rt.close()
            if dev:
                dev.close()

    def test_model_on_mock_fpga(self):
        toks, logits, (rows, fb, cpu_rows), ds = self.decode("mock", 4)
        cpu_toks, cpu_logits = self.cpu[0], self.cpu[1]
        self.assertEqual(toks, cpu_toks)
        self.assertGreater(rows, 0)
        self.assertEqual(fb, 0)
        # Qwen ffn_down has K = 4864 (76 groups > the tile's 64-group activation buffer): runs on the CPU by design
        self.assertEqual(cpu_rows, 24 * (len(self.ids) + 4))
        self.assertGreater(ds["device_cycles"], 0)
        for a, b in zip(logits, cpu_logits):
            self.assertLess(np.linalg.norm(a - b) / np.linalg.norm(b), 0.1)   # activation-quantisation scale (see top)

    def test_all_rows_fall_back_bit_identical(self):
        toks, logits, (rows, fb, _), ds = self.decode("mock:lost=1", 2)
        self.assertEqual(rows, 0)
        self.assertGreater(fb, 0)
        self.assertEqual(ds["lost"], 1)
        for a, b in zip(logits, self.cpu[1][:3]):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(toks, self.cpu[0][:2])

    def test_injected_error_and_hang(self):
        toks, logits, (rows, fb, _), ds = self.decode("mock:fail_submit=3,hang=5", 2, timeout_ms=20)
        self.assertEqual(fb, 2)
        self.assertEqual(ds["tile_errors"], 1)
        self.assertEqual(ds["timeouts"], 1)
        self.assertGreater(rows, 0)
        self.assertEqual(toks, self.cpu[0][:2])


@unittest.skipUnless(os.path.exists(OLMOE), "OLMoE model file not present")
class TestOlmoeRegions(unittest.TestCase):
    def test_expert_regions_through_one_device(self):
        from voidc.voidc import compile_source
        tmp = tempfile.mkdtemp(prefix="vzfpga_")
        q = os.path.join(tmp, "o.vzx")
        compile_source(open(os.path.join(ROOT, "lang", "olmoe.void")).read(), q, entry="olmoe", model_override=OLMOE)
        ids = np.load("/home/user/models/data/olmoe_en_wiki_eval.npy")[:4].tolist()
        m = vz_lib.Model(OLMOE, mode=vz_lib.MODE_RAM, max_seq=16)
        self.addCleanup(m.close)
        res = {}
        for spec in (None, "mock"):
            rt = vz_lib.Runtime(q, m, max_t=8, max_seq=16)
            dev = vz_lib.FpgaDevice(spec) if spec else None
            if dev:
                rt.set_backend("fpga", fdev=dev)
            res[spec] = (rt.run(ids, pos=0)[-1].copy(), rt.fpga_stats(), dev.stats() if dev else None)
            rt.close()
            if dev:
                dev.close()
        (a, (rows, fb, _), ds), b = res["mock"], res[None][0]
        self.assertGreater(rows, 1000)                     # attention + router + expert matrices
        self.assertEqual((fb, ds["tile_errors"], ds["timeouts"]), (0, 0, 0))
        self.assertEqual(int(np.argmax(a)), int(np.argmax(b)))
        self.assertLess(np.linalg.norm(a - b) / np.linalg.norm(b), 0.1)


if __name__ == "__main__":
    unittest.main(verbosity=1)
