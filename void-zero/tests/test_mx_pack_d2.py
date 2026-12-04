"""A7 (non-conflicting part) and the data for decision D2.

  * tools/vz_mx_pack.py vzm_to_lane: the lane-layout image dequantises bit for bit to the VZM MXFP4 tensor (numpy
    reference and the C engine's vz_dequant_row); its byte layout is the one rtl/vz_mx_lane.sv is verified with
    (tests/test_rtl_mx_lane.py pack()), and the exact lane integers equal that test's reference;
  * D2 measurement (CPU, float64 / the C kernel; no RTL claim): on real Qwen2.5-0.5B weight matrices re-quantised to
    MXFP4 and real token-embedding activations (plus heavy-tailed synthetic activations), the relative error of
    option (a) (int8 activations, exact epilogue) against VZ_DT_MXFP4 (option (b), fp32 activations), next to the
    error the CURRENT Q4 engine path has from its own int8 activations. Recorded in
    results/a_items/d2_mx_analysis.json for docs/VOID_ZERO_D2_MXFP4_DECISION.md. Nothing is decided here and the
    A7 gate ("bit-exact vs VZ_DT_MXFP4") is unchanged.
"""
import ctypes as C
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import vz_hdl as H  # noqa: E402
import vz_import as I  # noqa: E402
import vz_mx_pack as P  # noqa: E402
from test_mxfp4 import DT_MXFP4, c_dequant, lib  # noqa: E402
from test_rtl_mx_lane import pack as lane_pack, ref as lane_ref  # noqa: E402

QWEN = "/home/user/models/vzm/qwen2.5-0.5b-q4.vzm"
TOK = "/home/user/models/data/qwen_eval.npy"


def rel(a, b):
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


class TestMxPack(unittest.TestCase):
    def test_lane_image_roundtrip_and_layout(self):
        rng = np.random.default_rng(4)
        M, K = 24, 320
        w = (rng.standard_normal((M, K)) * np.exp(rng.standard_normal((M, 1)))).astype(np.float32)
        w[3, 70] = 0.0
        blob, deq = I.quant_mxfp4(w)
        lane, e8 = P.vzm_to_lane(blob, M, K)
        self.assertTrue(np.array_equal(P.lane_dequant(lane, e8), deq))
        self.assertTrue(np.array_equal(P.lane_dequant(lane, e8), c_dequant(lib(), blob, M, K)))
        codes = P.lane_codes(lane)
        xq = rng.integers(-128, 128, K)
        lo, hi = P.lane_dots(lane, xq)
        for r in (0, 3, 23):
            for g in range(K // 64):
                cg = codes[r, 64 * g:64 * g + 64].astype(np.int64)
                self.assertEqual(int.from_bytes(lane[r, g].tobytes(), "little"), lane_pack(cg))
                self.assertEqual((int(lo[r, g]), int(hi[r, g])), lane_ref(cg, xq[64 * g:64 * g + 64]))

    def test_int8_reference_vs_dequant(self):
        rng = np.random.default_rng(6)
        M, K = 64, 512
        blob, deq = I.quant_mxfp4(rng.standard_normal((M, K)).astype(np.float32))
        lane, e8 = P.vzm_to_lane(blob, M, K)
        x = rng.standard_normal(K).astype(np.float32)
        xq, sx, _ = H.quant_act(x)
        xd = (xq.astype(np.float64).reshape(-1, 64) * sx.astype(np.float64)[:, None]).reshape(-1)
        # exact: the int8 reference equals float64 of the dequantised weights times the dequantised activation
        self.assertLess(rel(P.mx_int8_ref(lane, e8, x), deq.astype(np.float64) @ xd), 1e-12)


@unittest.skipUnless(os.path.exists(QWEN) and os.path.exists(TOK), "BLOCKED: Qwen2.5-0.5B VZM / tokens not present")
class TestD2Measurement(unittest.TestCase):
    def test_d2_numbers(self):
        L = lib()
        meta, ents = I.read_vzm(QWEN)
        by = {e["name"]: e for e in ents}
        mm = np.memmap(QWEN, np.uint8, mode="r")

        def tensor(name):
            e = by[name]
            return I.dequant(bytes(mm[e["offset"]:e["offset"] + e["nbytes"]]), e["dtype"], e["shape"]), e

        emb, _ = tensor("tok_embd")
        toks = np.load(TOK)[:16].astype(np.int64)
        acts = {"token_embeddings_x_rmsnorm": [], "student_t3_heavy_tail": []}
        rng = np.random.default_rng(1)
        for t in toks:
            v = emb[t].astype(np.float64)
            acts["token_embeddings_x_rmsnorm"].append((v / np.sqrt((v * v).mean() + 1e-6)).astype(np.float32))
        names = [n for n in by if n.endswith(".wq") or n.endswith(".w_gate") or n.endswith(".w_down")]
        names = sorted(names)[:6]
        out, fp = {}, (lambda a: a.ctypes.data_as(C.POINTER(C.c_float)))
        for name in names:
            w, e = tensor(name)
            M, K = w.shape
            if K % 64:
                continue
            acts_t = acts["token_embeddings_x_rmsnorm"] if K == emb.shape[1] else []
            heavy = [rng.standard_t(3, K).astype(np.float32) for _ in range(8)]
            blob, deq = I.quant_mxfp4(w)
            lane, e8 = P.vzm_to_lane(blob, M, K)
            res = {}
            for kind, xs in (("token_embeddings_x_rmsnorm", acts_t), ("student_t3_heavy_tail", heavy)):
                if not xs:
                    continue
                ra, rq, rw = [], [], []
                for x in xs:
                    y_c = np.empty(M, np.float32)
                    self.assertEqual(L.vz_matmul_blob(DT_MXFP4, blob, M, K, fp(np.ascontiguousarray(x[None])), 1,
                                                      fp(y_c)), 0)
                    y_a = P.mx_int8_ref(lane, e8, x)
                    ra.append(rel(y_a, y_c.astype(np.float64)))
                    # context 1: the CURRENT engine Q4 path's own int8-activation effect (the VZM Q4 weights w,
                    # int8 vs fp32 activations): the error class the engine already runs full models with
                    xq, sx, _ = H.quant_act(x)
                    xd = (xq.astype(np.float64).reshape(-1, 64) * sx.astype(np.float64)[:, None]).reshape(-1)
                    w64 = w.astype(np.float64)
                    rq.append(rel(w64 @ xd, w64 @ x.astype(np.float64)))
                    # context 2: MXFP4's own weight error (MXFP4 vs the Q4 source weights, fp32 activations)
                    rw.append(rel(deq.astype(np.float64) @ x.astype(np.float64), w64 @ x.astype(np.float64)))
                res[kind] = dict(n_vectors=len(xs), rel_option_a_vs_VZ_DT_MXFP4_mean=float(np.mean(ra)),
                                 rel_option_a_vs_VZ_DT_MXFP4_max=float(np.max(ra)),
                                 rel_current_q4_path_int8_activation_effect_mean=float(np.mean(rq)),
                                 rel_current_q4_path_int8_activation_effect_max=float(np.max(rq)),
                                 rel_mxfp4_weight_requantisation_mean=float(np.mean(rw)),
                                 bit_exact_option_a_vs_VZ_DT_MXFP4=False)
            out[name] = dict(M=M, K=K, source_dtype=e["dtype"], results=res)
        self.assertTrue(out)
        os.makedirs(os.path.join(ROOT, "results", "a_items"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "a_items", "d2_mx_analysis.json"), "w") as f:
            json.dump(dict(label="MEASURED-CPU (numpy float64 / C kernel VZ_DT_MXFP4); weights: Qwen2.5-0.5B Q4 "
                                 "tensors dequantised and re-quantised to MXFP4 (no MXFP4 checkpoint available)",
                           matrices=out), f, indent=1)


if __name__ == "__main__":
    unittest.main()
