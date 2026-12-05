#!/usr/bin/env python3
"""Kimi K3.1 with the REAL checkpoint (moonshotai/Kimi-K3.1-Pro, pinned revision) — tests.

Local (metadata files in /home/user/models/kimi_meta, no network):
  * all 96 shard headers present; 497,340 tensors; their byte sizes add up to the index's total_size exactly;
  * every tensor of the 93-layer text decoder the executor needs exists with the expected dtype / shape
    (per layer kind: 69 KDA, 24 MLA/DSA; layer 0 dense; 92 MoE layers x 896 experts x 6 tensors);
  * tokenizer rebuilt from the checkpoint's data files (tiktoken.model SHA-256 checked): known encodings, BOS / EOS ids.
Network (opt-in, VZ_KIMI_NET=1; otherwise SKIPPED — needs huggingface.co reachable, ~10 GB of range reads):
  * the range reader returns bytes identical to a previously downloaded tensor slice;
  * layers 0-3 of the real model (KDA + dense MLP, KDA + MoE x 2, MLA/DSA + MoE) on a real prompt: VOID execution path
    vs the independent float64 reference (tools/vz_kimi_ref.py) — every sub-layer output rel <= 1e-5, identical
    expert routing; and prefill(T) + decode(1) == prefill(T+1) on those layers (state carry).
"""
import hashlib
import json
import os
import sys
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
META = os.environ.get("VZ_KIMI_META", "/home/user/models/kimi_meta")
HAVE_META = os.path.isdir(os.path.join(META, "hdr")) and len(os.listdir(os.path.join(META, "hdr"))) == 96
NET = os.environ.get("VZ_KIMI_NET") == "1"
OUT = os.path.join(ROOT, "results", "kimi_k31")


@unittest.skipUnless(HAVE_META, "BLOCKED: Kimi K3.1 shard headers not present (python3 tools/vz_kimi_hub.py fetches them)")
class TestKimiMetadata(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import vz_kimi_hub as H
        cls.hub = H.KimiHub(threads=1)

    def test_headers_cover_index(self):
        ix = json.load(open(os.path.join(META, "model.safetensors.index.json")))
        self.assertEqual(set(ix["weight_map"]), set(self.hub.T))
        self.assertEqual(sum(t["n"] for t in self.hub.T.values()), ix["metadata"]["total_size"])
        for n, t in self.hub.T.items():
            self.assertEqual(ix["weight_map"][n], t["shard"])

    def test_decoder_tensors(self):
        import vz_kimi_real as R
        m = R.KimiReal.__new__(R.KimiReal)
        m.hub = self.hub
        R.KimiReal.__init__(m, hub=self.hub)
        self.assertEqual((m.L, len(m.full), m.E, m.k), (93, 24, 896, 16))
        sh = {"q_proj": [12288, 7168], "q_b_proj": [18432, 1536], "kv_b_proj": [24576, 512], "kv_a_proj_with_mqa": [576, 7168],
              "routed_expert_down_proj": [3584, 7168], "routed_expert_up_proj": [7168, 3584], "gate": [896, 7168]}
        for l in range(m.L):
            for n in m.layer_names(l):
                self.assertTrue(self.hub.has(n), n)
                key = n.split(".")[-2]
                if n.endswith(".weight") and key in sh:
                    self.assertEqual(self.hub.info(n)["shape"], sh[key], n)
            if l:
                for e in (0, 895):
                    b = f"{R.PFX}layers.{l}.block_sparse_moe.experts.{e}."
                    self.assertEqual(self.hub.info(b + "w1.weight_packed")["shape"], [3072, 1792])
                    self.assertEqual(self.hub.info(b + "w2.weight_packed")["shape"], [3584, 1536])
                    self.assertEqual(self.hub.info(b + "w1.weight_scale")["shape"], [3072, 112])
        experts = [n for n in self.hub.T if ".experts." in n and n.startswith(R.PFX)]
        self.assertEqual(len(experts), 92 * 896 * 6)

    def test_tokenizer(self):
        import vz_kimi_tok as TK
        self.assertEqual(hashlib.sha256(open(os.path.join(META, "tiktoken.model"), "rb").read()).hexdigest(),
                         "b6c497a7469b33ced9c38afb1ad6e47f03f5e5dc05f15930799210ec050c5103")
        t = TK.KimiTokenizer(META)
        self.assertEqual(t.encode("The capital of France is"), [1008, 10484, 318, 15383, 387])
        self.assertEqual((t.bos, t.eos, t.n_base), (163584, 163585, 163584))
        s = "VOID ZERO runs Kimi: 1, 2, 3 — ✓"
        self.assertEqual(t.decode(t.encode(s)), s)


@unittest.skipUnless(HAVE_META and NET, "opt-in (VZ_KIMI_NET=1): streams real Kimi K3.1 weights from huggingface.co")
class TestKimiRealLayers(unittest.TestCase):
    def test_reader_bytes(self):
        import vz_kimi_hub as H
        h = H.KimiHub()
        n = "language_model.model.layers.1.block_sparse_moe.experts.0.w1.weight_packed"
        loc = os.path.join(META, "l1e0_w1_packed.bin")
        if not os.path.exists(loc):
            self.skipTest("reference slice not present")
        self.assertEqual(h.raw_many([n])[n], open(loc, "rb").read())

    def test_layers_0_3_vs_reference_and_state(self):
        import vz_kimi_real as R
        import vz_kimi_ref as F
        import vz_kimi_tok as TK
        N = 4
        ids = TK.KimiTokenizer(META).encode("The capital of France is", bos=True)
        m = R.KimiReal(max_seq=32)
        dump = {l: {} for l in range(N)}
        m.forward(ids, dump=dump, stop_after=N)
        ref, info = F.Ref(m.hub, m.c).forward_layers(ids, m.layer_names, N)
        rows = []
        for l in range(N):
            r = dict(layer=l, kind="MLA/DSA" if l in m.full else "KDA")
            for k in ("attn_in", "attn_out", "ffn_in", "ffn_out"):
                a, b = dump[l][k].astype(np.float64), ref[l][k].numpy()
                r[k] = float(np.abs(a - b).max() / np.abs(b).max())
                self.assertLess(r[k], 1e-5, (l, k))
            if l:
                v = m.routes[(l, 0)]["ids"]
                r["routing_identical"] = all(sorted(v[t]) == sorted(info[l][t]) for t in range(len(ids)))
                self.assertTrue(r["routing_identical"], l)
            rows.append(r)
        # state carry: prefill(T-1) then decode(1) == prefill(T) on the last position
        m2 = R.KimiReal(max_seq=32, hub=m.hub)
        d2 = {l: {} for l in range(N)}
        m2.forward(ids[:-1], stop_after=N)
        m2.forward(ids[-1:], dump=d2, stop_after=N)
        inc = []
        for l in range(N):
            a, b = d2[l]["ffn_out"][-1].astype(np.float64), dump[l]["ffn_out"][-1].astype(np.float64)
            inc.append(float(np.abs(a - b).max() / np.abs(b).max()))
            self.assertLess(inc[-1], 1e-5, l)
        os.makedirs(OUT, exist_ok=True)
        json.dump(dict(label="MEASURED-CPU: real Kimi K3.1 layers 0-3, VOID path vs independent float64 reference",
                       prompt_ids=ids, rows=rows, incremental_vs_prefill_rel=inc, hub=m.hub.stats(),
                       max_rss_mb=R.rss_mb()), open(os.path.join(OUT, "layers_0_3_check.json"), "w"), indent=1)


class TestMXZeroCopy(unittest.TestCase):
    """SPEED-B3: the expert tensor points at the checkpoint arrays (no repack copy); result must equal the repacked blob"""

    def test_zero_copy_matches_repacked_blob(self):
        import ctypes as C
        import vz_kimi as VK
        import vz_kimi_real as R
        rng = np.random.default_rng(5)
        M, K = 96, 512
        packed = rng.integers(0, 256, (M, K // 2), dtype=np.uint8)
        scale = rng.integers(115, 135, (M, K // 32), dtype=np.uint8)
        x = rng.standard_normal((4, K)).astype(np.float32)
        blob = np.frombuffer(VK.repack_mxfp4(packed, scale), np.uint8).copy()
        t = R.VzTensor()
        R.chk(R.LIB.vz_tensor_from_blob(C.byref(t), VK.DT_MXFP4, blob.ctypes.data, M, K), "ref")
        ref = np.empty((4, M), np.float32)
        R.LIB.vz_matmul(C.byref(t), R.P(x), 4, R.P(ref))
        np.testing.assert_array_equal(R.MX(packed, scale)(x), ref)
        with self.assertRaises(ValueError):
            R.MX(packed, scale[:, :-1])


class TestAsyncExpertFetch(unittest.TestCase):
    """S19: routed-expert fetch issued right after routing on its own pool, overlapped with the latent projection and
    the shared expert, experts computed chunk by chunk.  Synthetic MoE layer (real VOID kernels, slow fake fetch):
    output bit-identical to the blocking path for every chunk size, and the compute thread waits less."""

    def _model(self, async_experts, chunk, delay):
        import concurrent.futures as cf
        import time
        import vz_kimi_real as R
        rng = np.random.default_rng(11)
        d, lat, inter, E, k = 64, 64, 64, 24, 4
        m = object.__new__(R.KimiReal)
        m.k, m.E, m.lat, m.rscale, m.beta, m.lbeta, m.pos = k, E, lat, 2.5, 1.0, 0.0, 0
        m.routes, m.router_logits, m.router_bias = {}, {}, {}
        m.async_experts, m.expert_chunk = async_experts, chunk
        m.xbg = cf.ThreadPoolExecutor(2) if async_experts else None
        p = R.PFX + "layers.1.block_sparse_moe."
        W = {p + "gate.weight": rng.standard_normal((E, d)).astype(np.float32),
             p + "gate.e_score_correction_bias": rng.standard_normal(E).astype(np.float32) * 0.1,
             p + "routed_expert_down_proj.weight": rng.standard_normal((lat, d)).astype(np.float32) * 0.1,
             p + "routed_expert_norm.weight": np.ones(lat, np.float32),
             p + "routed_expert_up_proj.weight": rng.standard_normal((d, lat)).astype(np.float32) * 0.1,
             p + "shared_experts.gate_proj.weight": rng.standard_normal((inter, d)).astype(np.float32) * 0.1,
             p + "shared_experts.up_proj.weight": rng.standard_normal((inter, d)).astype(np.float32) * 0.1,
             p + "shared_experts.down_proj.weight": rng.standard_normal((d, inter)).astype(np.float32) * 0.1}
        EX = {}
        for e in range(E):
            for w, (M, K) in (("w1", (inter, lat)), ("w3", (inter, lat)), ("w2", (lat, inter))):
                EX[p + f"experts.{e}.{w}.weight_packed"] = rng.integers(0, 256, (M, K // 2), dtype=np.uint8)
                EX[p + f"experts.{e}.{w}.weight_scale"] = rng.integers(118, 128, (M, K // 32), dtype=np.uint8)

        def fetch(names):
            time.sleep(delay(names) if callable(delay) else delay)
            return {n: EX[n] for n in names}
        m.fetch = fetch
        m.eps = 1e-6
        return m, W

    def test_bit_identical_and_overlapped(self):
        x = np.random.default_rng(3).standard_normal((5, 64)).astype(np.float32)
        mA, W = self._model(False, 4, 0.05)
        stA = {}
        yA = mA.ffn(1, x, W, stA)
        for chunk in (1, 3, 4, 64):
            mB, _ = self._model(True, chunk, 0.05)
            stB = {}
            yB = mB.ffn(1, x, W, stB)
            np.testing.assert_array_equal(yA, yB)
            self.assertEqual(mA.routes, mB.routes)
            self.assertEqual(stA["experts"], stB["experts"])
            self.assertEqual(stA["expert_bytes"], stB["expert_bytes"])
        self.assertGreater(stA["experts"], 4)
        # S19b: first chunk arrives LAST (reverse arrival order) -> computed out of order, reduced in canonical order
        first = sorted(int(e) for e in np.array(mA.routes[(1, 0)]["ids"]).reshape(-1))[0]
        slow_first = lambda names: 0.15 if f"experts.{first}." in names[0] else 0.0  # noqa: E731
        mC, _ = self._model(True, 2, slow_first)
        np.testing.assert_array_equal(yA, mC.ffn(1, x, W, {}))
        self.assertLessEqual(stB["expert_fetch_s"], stA["expert_fetch_s"])

    def test_expert_sparse_draft(self):
        """VOID TOKEN DRAFTER: draft_experts=k (all) is identical to the full path; fewer experts compute fewer experts
        but still RECORD the full top-k routes (routing capture)."""
        x = np.random.default_rng(4).standard_normal((3, 64)).astype(np.float32)
        mA, W = self._model(True, 4, 0.0)
        stA = {}
        yA = mA.ffn(1, x, W, stA)
        mF, _ = self._model(True, 4, 0.0)
        mF.draft_experts = mF.k
        np.testing.assert_array_equal(yA, mF.ffn(1, x, W, {}))
        mD, _ = self._model(True, 4, 0.0)
        mD.draft_experts = 1
        stD = {}
        yD = mD.ffn(1, x, W, stD)
        self.assertEqual(mD.routes, mA.routes)                       # full routes recorded
        self.assertLessEqual(stD["experts"], 3)                      # <= 1 expert per token computed
        self.assertLess(stD["experts"], stA["experts"])
        self.assertFalse(np.array_equal(yA, yD))
        self.assertTrue(np.isfinite(yD).all())

    def test_prefetch_admission_in_executor(self):
        """S25: admitted prefetches (issued before routing) are consumed as hits, unneeded queued ones are cancelled,
        and the output stays bit-identical to the blocking path."""
        import time
        import vz_kimi_real as R  # noqa: F401
        from vz_prefetch_admission import PrefetchAdmission
        x = np.random.default_rng(5).standard_normal((2, 64)).astype(np.float32)
        mA, W = self._model(False, 4, 0.0)
        yA = mA.ffn(1, x, W, {})
        true = set(int(e) for e in np.array(mA.routes[(1, 0)]["ids"]).reshape(-1))
        mB, _ = self._model(True, 2, 0.02)
        mB.admission = PrefetchAdmission(expert_bytes=1, p_min=0.0)
        mB.full, mB.pf, mB.pf_rank = set(), {}, {}
        mB.ew = dict(win={"KDA": 1.0}, bw=6.0, eb=1.0, dense={})       # 6 slots
        st = {}
        mB.issue_prefetch(1, x, W, False, st)                            # predicted from the same router -> hits
        self.assertEqual(st["pf_slots"], 6)
        self.assertEqual(st["pf_issued"], 6)
        wrong = sorted(set(range(mB.E)) - true)[:3]                      # queued behind -> cancellable
        for e in wrong:
            mB.pf[1].setdefault(e, mB.xbg.submit(mB.fetch, mB.expert_names(1, [e])))
        time.sleep(0.01)
        yB = mB.ffn(1, x, W, st)
        np.testing.assert_array_equal(yA, yB)
        self.assertGreater(st["pf_hits"], 0)
        self.assertGreater(st["pf_cancelled"] + st["pf_wasted"], 0)
        self.assertGreater(mB.admission.iss[0], 0)                       # observed at routing time
        self.assertIsNotNone(mB.ew["bw"])


if __name__ == "__main__":
    unittest.main()
