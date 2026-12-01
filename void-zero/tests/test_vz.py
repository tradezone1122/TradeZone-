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
        m = V.Model(self.f32, max_seq=64)
        full = m.forward(self.ids, 0, all_logits=True)
        m.forward(self.ids[:6], 0)
        inc = [m.forward([t], 6 + i) for i, t in enumerate(self.ids[6:])]
        m.close()
        self.assertLess(rel(np.array(inc), full[6:]), 1e-5)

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
