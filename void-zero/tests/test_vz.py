#!/usr/bin/env python3
"""VOID ZERO automated tests (unittest). Run:  make && python3 tests/test_vz.py -v

Unit tests for every engine op exposed by libvoidzero.so, the importer (quantise / dequantise /
checksum / file round-trip) and an end-to-end test on a tiny randomly initialised Qwen2 model that
is compared against Hugging Face transformers (skipped if torch/transformers are not installed).
"""
import json
import os
import struct
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_import as I  # noqa: E402
import vz_lib as V  # noqa: E402

RNG = np.random.default_rng(1234)


def rel(a, b):
    return float(np.linalg.norm(np.asarray(a, np.float64) - b) / (np.linalg.norm(b) + 1e-300))


class TestOps(unittest.TestCase):
    def test_checksum_matches_python_definition(self):
        for n in (0, 1, 7, 8, 9, 1000, 4099):
            buf = RNG.integers(0, 256, n, dtype=np.uint8).tobytes()
            pad = (-len(buf)) % 8
            h = I.FNV_OFF
            for w in np.frombuffer(buf + b"\0" * pad, dtype="<u8").tolist():
                h = ((h ^ w) * I.FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
            self.assertEqual(V.lib().vzm_checksum(buf, len(buf)), h)

    def test_rmsnorm(self):
        x = RNG.standard_normal(896).astype(np.float32) * 3
        w = RNG.standard_normal(896).astype(np.float32)
        out = np.empty_like(x)
        V.lib().vz_rmsnorm(V.fptr(x), V.fptr(w), 896, 1e-6, V.fptr(out))
        ref = x / np.sqrt((x.astype(np.float64) ** 2).mean() + 1e-6) * w
        self.assertLess(rel(out, ref), 1e-6)

    def test_rope_matches_rotate_half(self):
        nh, hd, pos, theta = 3, 64, 37, 1e6
        v = RNG.standard_normal((nh, hd)).astype(np.float32)
        out = v.copy()
        V.lib().vz_rope(V.fptr(out), nh, hd, pos, theta)
        inv = (1.0 / theta ** (np.arange(0, hd, 2, dtype=np.int64).astype(np.float32) / hd)).astype(np.float32)
        ang = (np.float32(pos) * inv).astype(np.float32)
        cos, sin = np.concatenate([np.cos(ang)] * 2), np.concatenate([np.sin(ang)] * 2)
        rot = np.concatenate([-v[:, hd // 2:], v[:, :hd // 2]], axis=1)
        self.assertLess(rel(out, v * cos + rot * sin), 1e-5)

    def test_matmul_all_types(self):
        M, K = 200, 896
        W = (RNG.standard_normal((M, K)) * 0.05).astype(np.float32)
        for T in (1, 3, 4, 9):
            X = RNG.standard_normal((T, K)).astype(np.float32)
            for dt, q, tol in ((I.DT_F32, None, 1e-5), (I.DT_Q8, I.quant_q8, 0.015), (I.DT_Q4, I.quant_q4, 0.015)):
                if q is None:
                    blob, deq = W.tobytes(), W
                else:
                    blob, deq = q(W)
                Y = np.zeros((T, M), np.float32)
                self.assertEqual(V.lib().vz_matmul_blob(dt, blob, M, K, V.fptr(X), T, V.fptr(Y)), 0)
                self.assertLess(rel(Y, X.astype(np.float64) @ deq.T), tol, f"dtype {dt} T={T}")

    def test_matmul_batch_invariant(self):
        """Y for a token must not depend on how many tokens are processed together (any T)."""
        M, K = 70, 256
        W = (RNG.standard_normal((M, K)) * 0.05).astype(np.float32)
        X = RNG.standard_normal((9, K)).astype(np.float32)
        for dt, blob in ((I.DT_F32, W.tobytes()), (I.DT_Q8, I.quant_q8(W)[0]), (I.DT_Q4, I.quant_q4(W)[0])):
            full = np.zeros((9, M), np.float32)
            V.lib().vz_matmul_blob(dt, blob, M, K, V.fptr(X), 9, V.fptr(full))
            for t in range(9):
                one = np.zeros((1, M), np.float32)
                x1 = np.ascontiguousarray(X[t:t + 1])
                V.lib().vz_matmul_blob(dt, blob, M, K, V.fptr(x1), 1, V.fptr(one))
                np.testing.assert_array_equal(one[0], full[t], f"dtype {dt} token {t}")

    def test_matmul_outlier_activation(self):
        # one huge activation channel must not destroy the other 63 in its block beyond int8 resolution
        M, K = 64, 128
        W = (RNG.standard_normal((M, K)) * 0.05).astype(np.float32)
        X = RNG.standard_normal((1, K)).astype(np.float32)
        X[0, 5] = 300.0
        blob, deq = I.quant_q8(W)
        Y = np.zeros((1, M), np.float32)
        V.lib().vz_matmul_blob(I.DT_Q8, blob, M, K, V.fptr(X), 1, V.fptr(Y))
        self.assertLess(rel(Y, X.astype(np.float64) @ deq.T), 0.02)

    def test_quantisers_roundtrip_exact(self):
        W = (RNG.standard_normal((48, 192)) * 0.02).astype(np.float32)
        for dt, q in ((I.DT_Q8, I.quant_q8), (I.DT_Q4, I.quant_q4)):
            blob, deq = q(W)
            np.testing.assert_array_equal(I.dequant(blob, dt, W.shape), deq)
        self.assertLess(rel(I.quant_q8(W)[1], W), 0.01)
        self.assertLess(rel(I.quant_q4(W)[1], W), 0.12)

    def test_q4_fit_not_worse_than_minmax(self):
        W = (RNG.standard_t(4, (64, 256)) * 0.02).astype(np.float32)
        g = W.reshape(64, 4, 64)
        mn, mx = g.min(2, keepdims=True), g.max(2, keepdims=True)
        s = (mx - mn) / 15
        q = np.clip(np.rint((g - mn) / s), 0, 15)
        minmax = ((q * s + mn - g) ** 2).mean()
        self.assertLessEqual(((I.quant_q4(W)[1] - W) ** 2).mean(), minmax * 1.0001)

    def test_sampling(self):
        lg = RNG.standard_normal(1000).astype(np.float32)
        m = type("M", (), {"L": V.lib()})()
        self.assertEqual(V.Model.sample(m, lg, 0.0), int(np.argmax(lg)))
        self.assertEqual(V.Model.sample(m, lg, 1.0, 1e-9), int(np.argmax(lg)))
        picks = {V.Model.sample(m, lg, 1.0, 1.0, V.C.c_uint64(i + 1)) for i in range(50)}
        self.assertGreater(len(picks), 1)


def write_tiny_qwen2(d, seed=7):
    """A random Qwen2 checkpoint (F32 safetensors + config) small enough for unit tests."""
    cfg = dict(architectures=["Qwen2ForCausalLM"], model_type="qwen2", hidden_size=128, intermediate_size=256,
               num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, vocab_size=512,
               max_position_embeddings=256, rms_norm_eps=1e-6, rope_theta=10000.0, tie_word_embeddings=True,
               hidden_act="silu", bos_token_id=1, eos_token_id=2, use_sliding_window=False, torch_dtype="float32")
    r = np.random.default_rng(seed)
    t = {"model.embed_tokens.weight": r.standard_normal((512, 128)) * 0.5, "model.norm.weight": 1 + 0.1 * r.standard_normal(128)}
    for i in range(2):
        p = f"model.layers.{i}."
        for n, s in (("input_layernorm.weight", (128,)), ("post_attention_layernorm.weight", (128,))):
            t[p + n] = 1 + 0.1 * r.standard_normal(s)
        for n, s in (("self_attn.q_proj", (128, 128)), ("self_attn.k_proj", (64, 128)), ("self_attn.v_proj", (64, 128))):
            t[p + n + ".weight"] = r.standard_normal(s) * 0.09
            t[p + n + ".bias"] = r.standard_normal(s[0]) * 0.1
        for n, s in (("self_attn.o_proj.weight", (128, 128)), ("mlp.gate_proj.weight", (256, 128)),
                     ("mlp.up_proj.weight", (256, 128)), ("mlp.down_proj.weight", (128, 256))):
            t[p + n] = r.standard_normal(s) * 0.09
    hdr, off, blobs = {}, 0, []
    for k, v in t.items():
        b = np.ascontiguousarray(v, dtype="<f4").tobytes()
        hdr[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr).encode()
    h += b" " * ((-len(h)) % 8)
    with open(os.path.join(d, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))


def write_tiny_olmoe(d, seed=11):
    """A random OLMoE checkpoint (8 experts, top-2) in the original per-expert tensor naming."""
    cfg = dict(architectures=["OlmoeForCausalLM"], model_type="olmoe", hidden_size=128, intermediate_size=64,
               num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, vocab_size=320,
               max_position_embeddings=256, rms_norm_eps=1e-5, rope_theta=10000.0, tie_word_embeddings=False,
               hidden_act="silu", num_experts=8, num_experts_per_tok=2, norm_topk_prob=False, attention_bias=False,
               clip_qkv=None, bos_token_id=None, eos_token_id=2, pad_token_id=1, torch_dtype="float32")
    r = np.random.default_rng(seed)
    t = {"model.embed_tokens.weight": r.standard_normal((320, 128)) * 0.5, "model.norm.weight": 1 + 0.1 * r.standard_normal(128),
         "lm_head.weight": r.standard_normal((320, 128)) * 0.1}
    for i in range(2):
        p = f"model.layers.{i}."
        for n in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            t[p + n + ".weight"] = 1 + 0.1 * r.standard_normal(128)
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            t[p + "self_attn." + n + ".weight"] = r.standard_normal((128, 128)) * 0.09
        t[p + "mlp.gate.weight"] = r.standard_normal((8, 128)) * 0.3
        for e in range(8):
            q = p + f"mlp.experts.{e}."
            t[q + "gate_proj.weight"] = r.standard_normal((64, 128)) * 0.09
            t[q + "up_proj.weight"] = r.standard_normal((64, 128)) * 0.09
            t[q + "down_proj.weight"] = r.standard_normal((128, 64)) * 0.09
    hdr, off, blobs = {}, 0, []
    for k, v in t.items():
        b = np.ascontiguousarray(v, dtype="<f4").tobytes()
        hdr[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr).encode()
    h += b" " * ((-len(h)) % 8)
    with open(os.path.join(d, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))


class TestTinyMoE(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="vz_moe_")
        write_tiny_olmoe(cls.dir)
        cls.f32 = os.path.join(cls.dir, "moe-f32.vzm")
        cls.q4 = os.path.join(cls.dir, "moe-q4.vzm")
        I.build(cls.dir, cls.f32, "f32", verify=True)
        I.build(cls.dir, cls.q4, "q4", verify=True)
        cls.ids = [3, 17, 200, 45, 9, 311, 0, 77, 12, 300, 5, 6, 150, 151]

    def test_header(self):
        m = V.Model(self.f32)
        self.assertEqual((m.h.arch, m.h.n_experts, m.h.top_k, m.h.qk_norm, m.h.exp_ff), (2, 8, 2, 1, 64))
        self.assertEqual(m.verify(), 0)
        m.close()

    def test_stream_any_cache_size_identical_to_ram(self):
        ref = V.Model(self.q4, mode=V.MODE_RAM, max_seq=64)
        r = ref.forward(self.ids, 0, True)
        ref.close()
        for slots in (1, 2, 3, 16, 64):
            b = V.Model(self.q4, mode=V.MODE_STREAM, max_seq=64, io_threads=2, ring=2)
            b.set_expert_cache(slots)
            for _ in range(2):
                np.testing.assert_array_equal(b.forward(self.ids, 0, True), r, f"slots={slots}")
            st = b.stats()
            self.assertGreater(st["expert_misses"], 0)
            b.close()

    def test_kv_cache_incremental_equals_full(self):
        for path in (self.f32, self.q4):
            m = V.Model(path, max_seq=64)
            full = m.forward(self.ids, 0, all_logits=True)
            m.forward(self.ids[:6], 0)
            inc = [m.forward([t], 6 + i) for i, t in enumerate(self.ids[6:])]
            m.close()
            # batch verification must be EXACTLY token-by-token decoding (needed for lossless Sweep-Verify)
            np.testing.assert_array_equal(np.array(inc), full[6:])

    def test_against_transformers(self):
        try:
            import torch
            from transformers import AutoModelForCausalLM
        except Exception:
            self.skipTest("torch/transformers not installed")
        ref = AutoModelForCausalLM.from_pretrained(self.dir, dtype=torch.float32, attn_implementation="eager").eval()
        with torch.no_grad():
            r = ref(torch.tensor([self.ids])).logits[0].numpy()
        m = V.Model(self.f32, max_seq=64)
        a = m.forward(self.ids, 0, all_logits=True)
        m.close()
        self.assertLess(rel(a, r), 1e-5)


def write_tiny_olmo(d, seed=21, clip=0.6):
    """A random OLMo checkpoint: no norm weights (non-parametric LayerNorm), q/k/v clipping, untied head."""
    cfg = dict(architectures=["OlmoForCausalLM"], model_type="olmo", hidden_size=128, intermediate_size=256,
               num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, vocab_size=320,
               max_position_embeddings=256, rope_theta=10000.0, tie_word_embeddings=False, hidden_act="silu",
               attention_bias=False, clip_qkv=clip, pad_token_id=1, eos_token_id=2, torch_dtype="float32")
    r = np.random.default_rng(seed)
    t = {"model.embed_tokens.weight": r.standard_normal((320, 128)) * 0.5, "lm_head.weight": r.standard_normal((320, 128)) * 0.1}
    for i in range(2):
        p = f"model.layers.{i}."
        for n in ("q_proj", "k_proj", "v_proj", "o_proj"):
            t[p + "self_attn." + n + ".weight"] = r.standard_normal((128, 128)) * 0.12
        t[p + "mlp.gate_proj.weight"] = r.standard_normal((256, 128)) * 0.09
        t[p + "mlp.up_proj.weight"] = r.standard_normal((256, 128)) * 0.09
        t[p + "mlp.down_proj.weight"] = r.standard_normal((128, 256)) * 0.09
    hdr, off, blobs = {}, 0, []
    for k, v in t.items():
        b = np.ascontiguousarray(v, dtype="<f4").tobytes()
        hdr[k] = {"dtype": "F32", "shape": list(v.shape), "data_offsets": [off, off + len(b)]}
        off += len(b)
        blobs.append(b)
    h = json.dumps(hdr).encode()
    h += b" " * ((-len(h)) % 8)
    with open(os.path.join(d, "model.safetensors"), "wb") as f:
        f.write(struct.pack("<Q", len(h)) + h + b"".join(blobs))
    json.dump(cfg, open(os.path.join(d, "config.json"), "w"))


class TestTinyOlmo(unittest.TestCase):
    def test_against_transformers_and_stream(self):
        d = tempfile.mkdtemp(prefix="vz_olmo_")
        write_tiny_olmo(d)
        f32 = os.path.join(d, "olmo-f32.vzm")
        I.build(d, f32, "f32", verify=True)
        ids = [3, 17, 200, 45, 9, 311, 0, 77, 12, 300]
        m = V.Model(f32, max_seq=64)
        self.assertEqual((m.h.arch, m.h.norm_type), (3, 1))
        self.assertAlmostEqual(m.h.clip_qkv, 0.6, places=6)
        a = m.forward(ids, 0, all_logits=True)
        m.close()
        b = V.Model(f32, mode=V.MODE_STREAM, max_seq=64, io_threads=2, ring=2)
        np.testing.assert_array_equal(b.forward(ids, 0, True), a)
        b.close()
        try:
            import torch
            from transformers import AutoModelForCausalLM
        except Exception:
            self.skipTest("torch/transformers not installed")
        ref = AutoModelForCausalLM.from_pretrained(d, dtype=torch.float32, attn_implementation="eager").eval()
        with torch.no_grad():
            r = ref(torch.tensor([ids])).logits[0].numpy()
        self.assertLess(rel(a, r), 1e-5)


class TestPrefetch(unittest.TestCase):
    """Expert prefetch is a hint only: outputs must be bit-identical with it on or off."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="vz_pf_")
        write_tiny_olmoe(cls.dir)
        cls.q4 = os.path.join(cls.dir, "moe-q4.vzm")
        I.build(cls.dir, cls.q4, "q4", verify=False)

    def decode(self, mode, slots, table=None):
        m = V.Model(self.q4, mode=V.MODE_STREAM, max_seq=64, io_threads=2, ring=2)
        m.set_plan([1, 1], slots, False)
        if mode:
            m.set_prefetch(mode, 1, 3, 2, table)
        lg = m.forward([3, 17, 200, 45], 0)
        outs, pos = [lg], 4
        for _ in range(20):
            t = int(np.argmax(lg))
            lg = m.forward([t], pos)
            pos += 1
            outs.append(lg)
        st = m.stats()
        m.close()
        return np.array(outs), st

    def test_prefetch_bit_identical(self):
        ref, _ = self.decode(0, [2, 2])
        rng = np.random.default_rng(0)
        table = rng.random((2, 8, 8)).astype(np.float32)
        for mode, tab in ((1, None), (2, table)):
            for slots in ([2, 2], [3, 5], [8, 8]):
                out, st = self.decode(mode, slots, tab)
                np.testing.assert_array_equal(out, ref)
                self.assertGreater(st["pred_true"], 0)        # predictions were scored against the router
        _, st = self.decode(1, [2, 3])
        self.assertGreater(st["prefetch_issued"], 0)


class TestResidency(unittest.TestCase):
    """VOID MEMORY ENGINE: dense-layer residency, per-layer expert partitions, on-demand embedding rows."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="vz_res_")
        write_tiny_olmoe(cls.dir)
        cls.q4 = os.path.join(cls.dir, "moe-q4.vzm")
        cls.f32 = os.path.join(cls.dir, "moe-f32.vzm")
        I.build(cls.dir, cls.q4, "q4", verify=False)
        I.build(cls.dir, cls.f32, "f32", verify=False)
        cls.ids = [3, 17, 200, 45, 9, 311, 0, 77, 12, 300, 5, 6, 150, 151]
        m = V.Model(cls.q4, max_seq=64)
        cls.ref = m.forward(cls.ids, 0, True)
        m.close()

    def run_plan(self, dense, slots, embd, path=None, ref=None):
        # lazy open: a non-lazy open starts streaming immediately and may read layer 0 once before the plan
        # arrives (a real, documented behaviour), which made the exact read-count assertions racy
        m = V.Model(path or self.q4, mode=V.MODE_STREAM, max_seq=64, io_threads=2, ring=2, lazy=True)
        m.set_plan(dense, slots, embd)
        outs = [m.forward(self.ids, 0, True) for _ in range(3)]
        ls, st, rv = m.layer_stats(), m.stats(), m.verify_resident()
        m.close()
        for o in outs:
            np.testing.assert_array_equal(o, self.ref if ref is None else ref)
        return ls, st, rv

    def test_plans_bit_identical(self):
        for dense in ([0, 0], [1, 0], [0, 1], [1, 1]):
            for slots in ([1, 1], [3, 1], [8, 8], [2, 5]):
                for embd in (True, False):
                    self.run_plan(dense, slots, embd)

    def test_resident_layers_read_once(self):
        ls, st, rv = self.run_plan([1, 0], [8, 8], False)
        self.assertEqual(ls["dense_reads"][0], 1)          # loaded once, then 2 more forwards with no reads
        self.assertGreaterEqual(ls["dense_reads"][1], 3)   # streamed layer: read on every forward
        self.assertEqual(rv, 0)
        self.assertEqual(st["dense_hits"], 2)
        self.assertGreater(st["embedding_bytes_read"], 0)
        self.assertGreater(st["mem_dense_bytes"], 0)

    def test_full_residency_no_reads_after_warmup(self):
        m = V.Model(self.q4, mode=V.MODE_STREAM, max_seq=64, io_threads=2, ring=2)
        m.set_plan([1, 1], [8, 8], True)
        m.forward(self.ids, 0, True)
        m.reset_stats()
        np.testing.assert_array_equal(m.forward(self.ids, 0, True), self.ref)
        st = m.stats()
        m.close()
        self.assertEqual(st["bytes_read"], 0)               # everything resident: zero storage I/O
        self.assertEqual(st["mem_ring_bytes"], 0)           # no ring needed when nothing is streamed

    def test_lazy_open_reads_nothing_before_plan(self):
        m = V.Model(self.q4, mode=V.MODE_STREAM, max_seq=64, io_threads=2, ring=2, lazy=True)
        m.set_plan([1, 1], [4, 4], False)
        for _ in range(2):
            np.testing.assert_array_equal(m.forward(self.ids, 0, True), self.ref)
        self.assertEqual(m.layer_stats()["dense_reads"], [1.0, 1.0])   # exactly one load per resident layer
        m.close()

    def test_evict_and_reload(self):
        m = V.Model(self.q4, mode=V.MODE_STREAM, max_seq=64, io_threads=2, ring=2)
        m.set_plan([1, 1], [4, 4], True)
        m.forward(self.ids, 0, True)
        full = m.stats()["mem_dense_bytes"]
        m.set_plan([0, 1], [4, 4], True)                     # evict layer 0 under "budget pressure"
        self.assertLess(m.stats()["mem_dense_bytes"], full)
        np.testing.assert_array_equal(m.forward(self.ids, 0, True), self.ref)
        m.set_plan([1, 1], [4, 4], True)                     # bring it back
        np.testing.assert_array_equal(m.forward(self.ids, 0, True), self.ref)
        self.assertEqual(m.verify_resident(), 0)
        m.close()

    def test_f32_residency_matches_ram(self):
        a = V.Model(self.f32, max_seq=64)
        r = a.forward(self.ids, 0, True)
        a.close()
        self.run_plan([1, 0], [2, 3], False, path=self.f32, ref=r)


class TestAdaptiveMonitor(unittest.TestCase):
    """Phase 8: online trace, runtime monitor, expert-partition resize without flushing."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="vz_ad_")
        write_tiny_olmoe(cls.dir)
        cls.q4 = os.path.join(cls.dir, "moe-q4.vzm")
        I.build(cls.dir, cls.q4, "q4", verify=False)

    def decode(self, m, n, resize_at=None, new_slots=None):
        lg = m.forward([3, 17, 200, 45], 0)
        outs, pos = [lg], 4
        for i in range(n):
            if resize_at is not None and i == resize_at:
                m.resize_experts(new_slots)
            t = int(np.argmax(lg))
            lg = m.forward([t], pos)
            pos += 1
            outs.append(lg)
        return np.array(outs)

    def test_trace_matches_router(self):
        m = V.Model(self.q4, mode=V.MODE_STREAM, max_seq=64, io_threads=2, ring=2)
        m.set_plan([1, 1], [4, 4], False)
        m.trace_enable(32)
        cap = {}
        m.capture(cap)
        m.forward([3, 17, 200], 0)
        m.capture(None)
        tr = m.trace_read()
        self.assertEqual(tr.shape, (3, 2, 2))
        for l in range(2):
            r = cap[("router", l)].reshape(3, 8)
            np.testing.assert_array_equal(tr[:, l, :], np.sort(np.argsort(-r, axis=1)[:, :2], axis=1))
        self.assertEqual(len(m.trace_read()), 0)        # read clears
        m.close()

    def test_resize_keeps_results_and_cache(self):
        ref_m = V.Model(self.q4, max_seq=64)
        ref = self.decode(ref_m, 16)
        ref_m.close()
        for new in ([1, 1], [2, 7], [8, 8], [5, 2]):
            m = V.Model(self.q4, mode=V.MODE_STREAM, max_seq=64, io_threads=2, ring=2)
            m.set_plan([1, 0], [4, 4], False)
            out = self.decode(m, 16, resize_at=8, new_slots=new)
            mon = m.monitor()
            self.assertEqual(list(mon["layers"]["expert_slots"]), new)
            m.close()
            np.testing.assert_array_equal(out, ref)

    def test_resize_does_not_flush(self):
        m = V.Model(self.q4, mode=V.MODE_STREAM, max_seq=64, io_threads=2, ring=2)
        m.set_plan([1, 1], [8, 8], False)
        m.forward([3, 17, 200, 45, 9, 311], 0)            # 6 tokens x top-2 -> most of the 8 experts cached
        m.resize_experts([8, 8])                          # same size: nothing may be lost
        m.reset_stats(); m.monitor_reset()
        m.forward([3, 17, 200, 45, 9, 311], 0)
        st = m.stats()
        m.close()
        self.assertEqual(st["expert_misses"], 0)
        self.assertGreater(st["expert_hits"], 0)


class TestMemorySafety(unittest.TestCase):
    """Phase 8 part B: allocation guard with reasons, KV reservation, recovery from read errors/corruption."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="vz_safe_")
        write_tiny_olmoe(cls.dir)
        cls.q4 = os.path.join(cls.dir, "moe-q4.vzm")
        I.build(cls.dir, cls.q4, "q4", verify=False)
        cls.ids = [3, 17, 200, 45, 9, 311, 0, 77]
        m = V.Model(cls.q4, max_seq=64)
        cls.ref = m.forward(cls.ids, 0, True)
        m.close()

    def open(self):
        return V.Model(self.q4, mode=V.MODE_STREAM, max_seq=64, io_threads=2, ring=2, lazy=True)

    def test_plan_refused_with_reason_state_kept(self):
        m = self.open()
        m.set_plan([1, 1], [2, 2], False)
        np.testing.assert_array_equal(m.forward(self.ids, 0, True), self.ref)
        m.set_mem_limit(m.engine_mem() + 1000)                # almost nothing left
        with self.assertRaises(RuntimeError) as cm:
            m.set_plan([1, 1], [8, 8], False)                 # would need more expert slots
        self.assertIn("refused", str(cm.exception))
        self.assertGreater(m.stats()["refusals"], 0)
        np.testing.assert_array_equal(m.forward(self.ids, 0, True), self.ref)   # old plan still works
        with self.assertRaises(RuntimeError):
            m.resize_experts([8, 8])                          # growth refused too
        m.close()

    def test_kv_reservation_refuses_long_context(self):
        m = self.open()
        m.set_plan([1, 1], [2, 2], False)
        m.set_kv_reserve(8)
        m.forward(self.ids, 0)                                # exactly 8 positions: allowed
        with self.assertRaises(RuntimeError) as cm:
            m.forward([5], 8)
        self.assertIn("KV reservation", str(cm.exception))
        m.set_kv_reserve(16)
        m.forward([5], 8)                                     # after growing the reservation: allowed
        m.close()

    def test_recovery_bounce_when_resident_load_refused(self):
        m = self.open()
        m.set_plan([1, 1], [2, 2], False)                     # planned resident, not loaded yet (lazy)
        dense, _ = m.layer_bytes()
        m.set_mem_limit(m.engine_mem() + max(dense) + 4096)   # room for the bounce buffer, not for 2 layers
        for _ in range(2):
            np.testing.assert_array_equal(m.forward(self.ids, 0, True), self.ref)
        st = m.stats()
        self.assertGreater(st["recoveries"], 0)
        self.assertGreater(st["refusals"], 0)
        m.close()

    def test_read_errors_retried_then_reported_then_recovered(self):
        m = self.open()
        m.set_plan([0, 0], [1, 1], False)                     # everything streamed: many reads
        m.forward(self.ids, 0, True)
        V.Model.inject_fault(1, 2)                            # 2 failures: absorbed by the retries
        np.testing.assert_array_equal(m.forward(self.ids, 0, True), self.ref)
        V.Model.inject_fault(1, 1000)                         # persistent failure: reported, not a crash
        with self.assertRaises(RuntimeError) as cm:
            m.forward(self.ids, 0, True)
        self.assertIn("I/O error", str(cm.exception))
        V.Model.inject_fault(1, 0)                            # device back: same model object works again
        np.testing.assert_array_equal(m.forward(self.ids, 0, True), self.ref)
        m.close()

    def test_corruption_detected_and_recovered(self):
        m = self.open()
        m.set_plan([1, 1], [2, 2], False)
        V.Model.inject_fault(2, 1)                            # one corrupted resident load: re-read fixes it
        np.testing.assert_array_equal(m.forward(self.ids, 0, True), self.ref)
        self.assertGreater(m.stats()["recoveries"], 0)
        m.close()
        m = self.open()
        m.set_plan([1, 1], [2, 2], False)
        V.Model.inject_fault(2, 100)                          # stays corrupted: reported, never used
        with self.assertRaises(RuntimeError) as cm:
            m.forward(self.ids, 0, True)
        self.assertIn("checksum", str(cm.exception))
        V.Model.inject_fault(2, 0)
        np.testing.assert_array_equal(m.forward(self.ids, 0, True), self.ref)
        m.close()


class TestHeadModes(unittest.TestCase):
    """Phase 8 part E: streamed LM head is bit-identical; exact top-K gives the exact top-K tokens/logits."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="vz_head_")
        write_tiny_olmoe(cls.dir)
        cls.q8 = os.path.join(cls.dir, "moe-q8.vzm")
        I.build(cls.dir, cls.q8, "q8", verify=False)
        cls.ids = [3, 17, 200, 45, 9, 311, 0, 77]

    def decode(self, mode, hot=(), topk=1, n=12):
        m = V.Model(self.q8, mode=V.MODE_STREAM, max_seq=64, io_threads=2, ring=2, lazy=True)
        m.set_plan([1, 1], [8, 8], False)
        if mode:
            m.set_head_mode(mode, hot, topk)
        lg = m.forward(self.ids, 0)
        outs, pos = [lg], len(self.ids)
        for _ in range(n):
            t = int(np.argmax(lg))
            lg = m.forward([t], pos)
            pos += 1
            outs.append(lg)
        hs = m.head_stats()
        m.close()
        return np.array(outs), hs

    def test_streamed_head_bit_identical(self):
        ref, _ = self.decode(0)
        out, hs = self.decode(1)
        np.testing.assert_array_equal(out, ref)
        self.assertGreater(hs["bytes_read"], 0)

    def test_exact_topk(self):
        ref, _ = self.decode(0)
        hot = list(range(0, 320, 5))                          # 64 "hot" rows
        for k in (1, 5):
            out, hs = self.decode(2, hot, k)
            for r, o in zip(ref, out):
                top_r = np.argsort(-r, kind="stable")[:k]
                top_o = np.argsort(-o, kind="stable")[:k]
                np.testing.assert_array_equal(top_r, top_o)
                np.testing.assert_array_equal(r[top_r], o[top_o])
            self.assertGreater(hs["rows_computed"], 0)


class TestKVCache(unittest.TestCase):
    """Phase 8 part F: paged KV cache (any page size bit-identical), int8 KV (bounded error), page release."""

    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="vz_kv_")
        write_tiny_olmoe(cls.dir)
        cls.f32 = os.path.join(cls.dir, "moe-f32.vzm")
        I.build(cls.dir, cls.f32, "f32", verify=False)
        cls.ids = list(np.random.default_rng(3).integers(0, 320, 40))

    def run_kv(self, kv_type, page, mode=V.MODE_RAM):
        m = V.Model(self.f32, mode=mode, max_seq=64)
        m.set_kv(kv_type, page)
        full = m.forward(self.ids[:30], 0, True)
        inc = [m.forward([t], 30 + i) for i, t in enumerate(self.ids[30:])]
        st = m.stats()
        m.close()
        return np.concatenate([full, np.array(inc)]), st["kv_cache_bytes"]

    def test_page_size_invariant(self):
        ref, _ = self.run_kv(0, 64)
        for page in (1, 7, 16, 63):
            out, _ = self.run_kv(0, page)
            np.testing.assert_array_equal(out, ref)

    def test_q8_kv_error_and_size(self):
        ref, b32 = self.run_kv(0, 16)
        out, b8 = self.run_kv(1, 16)
        self.assertLess(rel(out, ref), 0.02)
        self.assertTrue(np.mean(out.argmax(1) == ref.argmax(1)) > 0.9)
        self.assertLess(b8, b32 * 0.4)                      # int8 + scales vs float32

    def test_release_and_reuse(self):
        m = V.Model(self.f32, max_seq=64)
        m.set_kv(0, 8)
        a = m.forward(self.ids[:20], 0, True)
        before = m.stats()["kv_cache_bytes"]
        self.assertGreater(m.kv_release(8), 0)               # keep the first 8 positions (a shared prefix)
        self.assertLess(m.stats()["kv_cache_bytes"], before)
        b = m.forward(self.ids[8:20], 8, True)               # recompute the rest on top of the kept prefix
        np.testing.assert_array_equal(b, a[8:])
        m.close()


class TestTinyModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.mkdtemp(prefix="vz_tiny_")
        write_tiny_qwen2(cls.dir)
        cls.f32 = os.path.join(cls.dir, "tiny-f32.vzm")
        cls.q8 = os.path.join(cls.dir, "tiny-q8.vzm")
        I.build(cls.dir, cls.f32, "f32", verify=True)
        I.build(cls.dir, cls.q8, "q8", verify=True)
        cls.ids = [3, 17, 200, 45, 9, 511, 0, 77, 12, 300, 5, 6]

    def test_importer_rejects_missing_weight(self):
        d = tempfile.mkdtemp(prefix="vz_bad_")
        write_tiny_qwen2(d)
        cfg = json.load(open(os.path.join(d, "config.json")))
        cfg["num_hidden_layers"] = 3          # file only has 2 layers -> must refuse
        json.dump(cfg, open(os.path.join(d, "config.json"), "w"))
        with self.assertRaises(SystemExit):
            I.build(d, os.path.join(d, "x.vzm"), "f32", verify=False)

    def test_file_integrity(self):
        m = V.Model(self.f32)
        self.assertEqual(m.verify(), 0)
        self.assertEqual((m.h.n_layers, m.h.d_model, m.h.n_heads, m.h.n_kv, m.h.head_dim), (2, 128, 4, 2, 32))
        m.close()

    def test_kv_cache_incremental_equals_full(self):
        for path, tol in ((self.f32, 1e-5), (self.q8, 1e-5)):
            m = V.Model(path, max_seq=64)
            full = m.forward(self.ids, 0, all_logits=True)
            m.forward(self.ids[:5], 0)
            inc = [m.forward([t], 5 + i) for i, t in enumerate(self.ids[5:])]
            m.close()
            self.assertLess(rel(np.array(inc), full[5:]), tol, path)

    def test_dense_residency_tied_embeddings(self):
        a = V.Model(self.q8, mode=V.MODE_RAM, max_seq=64)
        r = a.forward(self.ids, 0, True)
        a.close()
        b = V.Model(self.q8, mode=V.MODE_STREAM, max_seq=64, io_threads=2, ring=2)
        b.set_plan([1, 0], None, False)                   # embd_resident ignored: tied to the LM head
        for _ in range(2):
            np.testing.assert_array_equal(b.forward(self.ids, 0, True), r)
        b.close()

    def test_stream_mode_identical_to_ram(self):
        a = V.Model(self.q8, mode=V.MODE_RAM, max_seq=64)
        b = V.Model(self.q8, mode=V.MODE_STREAM, max_seq=64, io_threads=2, ring=2)
        for _ in range(3):  # several forwards: the ring keeps cycling through the layers
            np.testing.assert_array_equal(a.forward(self.ids, 0, True), b.forward(self.ids, 0, True))
        st = b.stats()
        self.assertGreater(st["layer_loads"], 0)
        a.close()
        b.close()

    def test_against_transformers(self):
        try:
            import torch
            from transformers import AutoModelForCausalLM
        except Exception:
            self.skipTest("torch/transformers not installed")
        ref = AutoModelForCausalLM.from_pretrained(self.dir, dtype=torch.float32, attn_implementation="eager").eval()
        with torch.no_grad():
            r = ref(torch.tensor([self.ids])).logits[0].numpy()
        m = V.Model(self.f32, max_seq=64)
        a = m.forward(self.ids, 0, all_logits=True)
        m.close()
        self.assertLess(rel(a, r), 1e-5)
        self.assertTrue(np.array_equal(a.argmax(1), r.argmax(1)))


if __name__ == "__main__":
    unittest.main()
