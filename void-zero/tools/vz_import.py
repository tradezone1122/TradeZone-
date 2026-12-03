#!/usr/bin/env python3
"""VOID ZERO — model importer: Hugging Face safetensors -> VZM v1.

    python3 tools/vz_import.py <hf_model_dir> <out.vzm> --wtype f32|q8|q4 [--verify]

Dependencies: numpy only. The safetensors container is parsed by hand (8-byte header length,
JSON header, raw little-endian data) so the importer does not depend on any inference library.

VZM v1 layout (all integers little-endian):
    [0, 4096)            fixed header  (struct HDR below)
    [4096, data_offset)  tensor table (n_tensors x 192 B) + UTF-8 JSON metadata (for humans/tools)
    [data_offset, ...)   tensor data. Global tensors first, then every layer as ONE contiguous region
                         aligned to 4096 B (so a layer can be streamed with a single O_DIRECT read).
Weight dtypes:
    0 F32    : row-major float32
    1 Q8G64  : u8 codes [M][K] (code = q + 128, symmetric), then f16 scale [M][K/64], f16 min [M][K/64]
    2 Q4G64  : nibbles, per row K/64 chunks of 32 B (byte i: low = col i, high = col 32+i of the chunk),
               then f16 scale [M][K/64], f16 min [M][K/64]   (asymmetric: w = s*q + m, q in 0..15)
    Dequantisation for both: w = scale * code + min   (Q8: min = -128 * scale)
Each section is padded to 64 B. Each tensor stores an FNV-1a-64 checksum of its bytes.

The VZM v0 format used by vz_stream (magic "VZ0M", synthetic square layers) is untouched;
v1 has a different magic ("VZ1M"), so neither reader can misread the other's files.
"""
import argparse
import json
import os
import struct
import sys
import time

import numpy as np

MAGIC = 0x4D315A56  # "VZ1M"
VERSION = 1
DT_F32, DT_Q8, DT_Q4, DT_MXFP4 = 0, 1, 2, 3
DT_NAMES = {DT_F32: "f32", DT_Q8: "q8g64", DT_Q4: "q4g64", DT_MXFP4: "mxfp4"}
MX_BLOCK = 32
GROUP = 64
ENTRY = 192
HDR_FMT = "<IIQQI" + "I" * 12 + "dd" + "I" * 4 + "I" * 5 + "If"   # see vz_llm.h: vzm_header
# the last 5 fields (n_experts, top_k, norm_topk, qk_norm, exp_ff) were appended for MoE; files written
# before they existed have zeros there, which means "dense model" -> old files stay valid.
# Then (norm_type, clip_qkv) were appended for OLMo: zeros = RMSNorm, no clipping -> old files stay valid.
FNV_OFF, FNV_PRIME = 0xCBF29CE484222325, 0x100000001B3


# --------------------------------------------------------------------------- safetensors

class SafeTensors:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(n))
        self.base = 8 + n
        self.meta = self.header.pop("__metadata__", None)
        self.mm = np.memmap(path, dtype=np.uint8, mode="r")

    def names(self):
        return list(self.header.keys())

    def get(self, name) -> np.ndarray:
        h = self.header[name]
        a, b = h["data_offsets"]
        raw = self.mm[self.base + a:self.base + b]
        shape = h["shape"]
        dt = h["dtype"]
        if dt == "BF16":
            u = raw.view("<u2").astype(np.uint32) << 16
            return u.view(np.float32).reshape(shape)
        if dt == "F16":
            return raw.view("<f2").astype(np.float32).reshape(shape)
        if dt == "F32":
            return raw.view("<f4").astype(np.float32).reshape(shape)
        raise ValueError(f"unsupported dtype {dt} for {name}")


def open_model(d):
    idx = os.path.join(d, "model.safetensors.index.json")
    files = {}
    if os.path.exists(idx):
        wm = json.load(open(idx))["weight_map"]
        shards = {f: SafeTensors(os.path.join(d, f)) for f in sorted(set(wm.values()))}
        for n, f in wm.items():
            files[n] = shards[f]
    else:
        st = SafeTensors(os.path.join(d, "model.safetensors"))
        for n in st.names():
            files[n] = st
    return files


# --------------------------------------------------------------------------- architectures

class Qwen2Adapter:
    """Qwen2ForCausalLM (also covers Llama-style decoders with q/k/v bias)."""
    arch_id = 1
    name = "qwen2"

    def __init__(self, cfg):
        self.c = cfg
        self.L = cfg["num_hidden_layers"]
        self.d = cfg["hidden_size"]
        self.nh = cfg["num_attention_heads"]
        self.nkv = cfg["num_key_value_heads"]
        self.hd = cfg.get("head_dim", self.d // self.nh)
        self.ff = cfg["intermediate_size"]
        self.V = cfg["vocab_size"]
        self.tie = bool(cfg.get("tie_word_embeddings", False))

    def plan(self):
        """(vzm_name, hf_name, expected_shape, is_matrix, layer) in on-disk order."""
        d, hd, nh, nkv, ff, V = self.d, self.hd, self.nh, self.nkv, self.ff, self.V
        out = [("tok_embd", "model.embed_tokens.weight", (V, d), True, -1),
               ("out_norm", "model.norm.weight", (d,), False, -1)]
        if not self.tie:
            out.append(("lm_head", "lm_head.weight", (V, d), True, -1))
        out = [o + ("G",) for o in out]
        for i in range(self.L):
            p = f"model.layers.{i}."
            out += [
                (f"blk.{i}.attn_norm", p + "input_layernorm.weight", (d,), False, i),
                (f"blk.{i}.wq", p + "self_attn.q_proj.weight", (nh * hd, d), True, i),
                (f"blk.{i}.bq", p + "self_attn.q_proj.bias", (nh * hd,), False, i),
                (f"blk.{i}.wk", p + "self_attn.k_proj.weight", (nkv * hd, d), True, i),
                (f"blk.{i}.bk", p + "self_attn.k_proj.bias", (nkv * hd,), False, i),
                (f"blk.{i}.wv", p + "self_attn.v_proj.weight", (nkv * hd, d), True, i),
                (f"blk.{i}.bv", p + "self_attn.v_proj.bias", (nkv * hd,), False, i),
                (f"blk.{i}.wo", p + "self_attn.o_proj.weight", (d, nh * hd), True, i),
                (f"blk.{i}.ffn_norm", p + "post_attention_layernorm.weight", (d,), False, i),
                (f"blk.{i}.w_gate", p + "mlp.gate_proj.weight", (ff, d), True, i),
                (f"blk.{i}.w_up", p + "mlp.up_proj.weight", (ff, d), True, i),
                (f"blk.{i}.w_down", p + "mlp.down_proj.weight", (d, ff), True, i),
            ]
        # 6th field: alignment key. A new key starts a 4096-aligned region (one per layer here).
        return [o if len(o) == 6 else o + (f"L{o[4]}",) for o in out]

    def ignorable(self, hf_name):
        return self.tie and hf_name == "lm_head.weight"

    def header_fields(self):
        c = self.c
        return dict(arch=self.arch_id, n_layers=self.L, d_model=self.d, n_heads=self.nh, n_kv=self.nkv,
                    head_dim=self.hd, d_ff=self.ff, vocab=self.V, max_pos=c.get("max_position_embeddings", 0),
                    tie=int(self.tie), qkv_bias=1, rope_theta=float(c.get("rope_theta", 10000.0)),
                    rms_eps=float(c.get("rms_norm_eps", 1e-6)),
                    bos=c.get("bos_token_id") or 0, eos=c.get("eos_token_id") or 0,
                    n_experts=0, top_k=0, norm_topk=0, qk_norm=0, exp_ff=0)


class OlmoeAdapter:
    """OlmoeForCausalLM: Llama-style attention without bias, RMSNorm on the full q and k projections,
    and a sparse MoE MLP (softmax router -> top-k experts, each a SwiGLU MLP).
    On-disk layer layout: [dense part: norms, attention, router] then one 4096-aligned block per
    expert [w_gate | w_up | w_down], so the engine can read exactly the experts the router selects."""
    arch_id = 2
    name = "olmoe"

    def __init__(self, cfg):
        self.c = cfg
        self.L, self.d = cfg["num_hidden_layers"], cfg["hidden_size"]
        self.nh, self.nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.hd = cfg.get("head_dim", self.d // self.nh)
        self.ff, self.V = cfg["intermediate_size"], cfg["vocab_size"]
        self.E, self.k = cfg["num_experts"], cfg["num_experts_per_tok"]
        self.tie = bool(cfg.get("tie_word_embeddings", False))

    def plan(self):
        d, hd, nh, nkv, ff, V, E = self.d, self.hd, self.nh, self.nkv, self.ff, self.V, self.E
        out = [("tok_embd", "model.embed_tokens.weight", (V, d), True, -1, "G"),
               ("out_norm", "model.norm.weight", (d,), False, -1, "G")]
        if not self.tie:
            out.append(("lm_head", "lm_head.weight", (V, d), True, -1, "G"))
        for i in range(self.L):
            p, k = f"model.layers.{i}.", f"L{i}"
            out += [
                (f"blk.{i}.attn_norm", p + "input_layernorm.weight", (d,), False, i, k),
                (f"blk.{i}.wq", p + "self_attn.q_proj.weight", (nh * hd, d), True, i, k),
                (f"blk.{i}.wk", p + "self_attn.k_proj.weight", (nkv * hd, d), True, i, k),
                (f"blk.{i}.wv", p + "self_attn.v_proj.weight", (nkv * hd, d), True, i, k),
                (f"blk.{i}.wo", p + "self_attn.o_proj.weight", (d, nh * hd), True, i, k),
                (f"blk.{i}.q_norm", p + "self_attn.q_norm.weight", (nh * hd,), False, i, k),
                (f"blk.{i}.k_norm", p + "self_attn.k_norm.weight", (nkv * hd,), False, i, k),
                (f"blk.{i}.ffn_norm", p + "post_attention_layernorm.weight", (d,), False, i, k),
                # router kept in float32 (tiny, and expert selection is discontinuous in its output)
                (f"blk.{i}.router", p + "mlp.gate.weight", (E, d), False, i, k),
            ]
            for e in range(E):
                q, ke = p + f"mlp.experts.{e}.", f"L{i}E{e}"
                out += [(f"blk.{i}.exp.{e}.w_gate", q + "gate_proj.weight", (ff, d), True, i, ke),
                        (f"blk.{i}.exp.{e}.w_up", q + "up_proj.weight", (ff, d), True, i, ke),
                        (f"blk.{i}.exp.{e}.w_down", q + "down_proj.weight", (d, ff), True, i, ke)]
        return out

    def ignorable(self, hf_name):
        return self.tie and hf_name == "lm_head.weight"

    def header_fields(self):
        c = self.c
        return dict(arch=self.arch_id, n_layers=self.L, d_model=self.d, n_heads=self.nh, n_kv=self.nkv,
                    head_dim=self.hd, d_ff=self.ff, vocab=self.V, max_pos=c.get("max_position_embeddings", 0),
                    tie=int(self.tie), qkv_bias=0, rope_theta=float(c.get("rope_theta", 10000.0)),
                    rms_eps=float(c.get("rms_norm_eps", 1e-5)),
                    bos=c.get("bos_token_id") or 0, eos=c.get("eos_token_id") or 0,
                    n_experts=self.E, top_k=self.k, norm_topk=int(bool(c.get("norm_topk_prob", False))),
                    qk_norm=1, exp_ff=self.ff)


class OlmoAdapter:
    """OlmoForCausalLM (OLMo-1B-0724-hf): non-parametric LayerNorm (no norm weights in the checkpoint),
    attention without bias and optional q/k/v clipping, dense SwiGLU MLP, untied LM head."""
    arch_id = 3
    name = "olmo"

    def __init__(self, cfg):
        self.c = cfg
        self.L, self.d = cfg["num_hidden_layers"], cfg["hidden_size"]
        self.nh, self.nkv = cfg["num_attention_heads"], cfg["num_key_value_heads"]
        self.hd = cfg.get("head_dim", self.d // self.nh)
        self.ff, self.V = cfg["intermediate_size"], cfg["vocab_size"]
        self.tie = bool(cfg.get("tie_word_embeddings", False))

    def plan(self):
        d, hd, nh, nkv, ff, V = self.d, self.hd, self.nh, self.nkv, self.ff, self.V
        out = [("tok_embd", "model.embed_tokens.weight", (V, d), True, -1, "G")]
        if not self.tie:
            out.append(("lm_head", "lm_head.weight", (V, d), True, -1, "G"))
        for i in range(self.L):
            p, k = f"model.layers.{i}.", f"L{i}"
            out += [(f"blk.{i}.wq", p + "self_attn.q_proj.weight", (nh * hd, d), True, i, k),
                    (f"blk.{i}.wk", p + "self_attn.k_proj.weight", (nkv * hd, d), True, i, k),
                    (f"blk.{i}.wv", p + "self_attn.v_proj.weight", (nkv * hd, d), True, i, k),
                    (f"blk.{i}.wo", p + "self_attn.o_proj.weight", (d, nh * hd), True, i, k),
                    (f"blk.{i}.w_gate", p + "mlp.gate_proj.weight", (ff, d), True, i, k),
                    (f"blk.{i}.w_up", p + "mlp.up_proj.weight", (ff, d), True, i, k),
                    (f"blk.{i}.w_down", p + "mlp.down_proj.weight", (d, ff), True, i, k)]
        return out

    def ignorable(self, hf_name):
        return self.tie and hf_name == "lm_head.weight"

    def header_fields(self):
        c = self.c
        return dict(arch=self.arch_id, n_layers=self.L, d_model=self.d, n_heads=self.nh, n_kv=self.nkv,
                    head_dim=self.hd, d_ff=self.ff, vocab=self.V, max_pos=c.get("max_position_embeddings", 0),
                    tie=int(self.tie), qkv_bias=0, rope_theta=float(c.get("rope_theta", 10000.0)),
                    rms_eps=1e-5,                       # OlmoLayerNorm uses a fixed eps of 1e-5
                    bos=c.get("bos_token_id") or 0, eos=c.get("eos_token_id") or 0,
                    n_experts=0, top_k=0, norm_topk=0, qk_norm=0, exp_ff=0,
                    norm_type=1, clip_qkv=float(c.get("clip_qkv") or 0.0))


ADAPTERS = {"qwen2": Qwen2Adapter, "olmoe": OlmoeAdapter, "olmo": OlmoAdapter}


# --------------------------------------------------------------------------- quantisation

def pad64(b: bytes) -> bytes:
    return b + b"\0" * ((-len(b)) % 64)


def padn(n: int) -> int:
    return n + (-n) % 64


def _q4_fit(g, s, m, iters=4):
    """Alternate: codes q = round((w-m)/s) clipped to [0,15]; then the least-squares (s, m) for those
    codes (linear regression of w on q per group). Returns s, m, q, mse  (all per group)."""
    for _ in range(iters):
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(s > 0, np.rint((g - m) / s), 0.0)
        q = np.clip(q, 0, 15)
        n = g.shape[-1]
        sq, sw = q.sum(-1, keepdims=True), g.sum(-1, keepdims=True)
        sqq, sqw = (q * q).sum(-1, keepdims=True), (q * g).sum(-1, keepdims=True)
        den = n * sqq - sq * sq
        ok = den > 0
        s_new = np.where(ok, (n * sqw - sq * sw) / np.where(ok, den, 1), s)
        m_new = np.where(ok, (sw - s_new * sq) / n, m)
        good = s_new > 0
        s, m = np.where(good, s_new, s), np.where(good, m_new, m)
    # final codes with f16-rounded parameters (what is actually stored)
    s = s.astype(np.float16).astype(np.float32)
    m = m.astype(np.float16).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(s > 0, np.rint((g - m) / s), 0.0)
    q = np.clip(q, 0, 15)
    mse = ((q * s + m - g) ** 2).mean(-1, keepdims=True)
    return s, m, q, mse


def quant_q4(w):
    """Asymmetric 4-bit, group 64. Scale/min chosen to minimise squared error: several shrunken
    min-max starting ranges, each refined by alternating least squares; best per group is kept."""
    M, K = w.shape
    g = w.reshape(M, K // GROUP, GROUP).astype(np.float32)
    mn, mx = g.min(axis=2, keepdims=True), g.max(axis=2, keepdims=True)
    best = None
    for shrink in (1.0, 0.95, 0.9, 0.85, 0.8):
        c, h = (mx + mn) / 2, (mx - mn) / 2 * shrink
        s0, m0 = 2 * h / 15.0, c - h
        s, m, q, mse = _q4_fit(g, np.where(s0 > 0, s0, 0.0), m0)
        if best is None:
            best = [s, m, q, mse]
        else:
            sel = mse < best[3]
            for i, v in enumerate((s, m, q, mse)):
                best[i] = np.where(sel, v, best[i])
    s, m, q, _ = best
    q = q.astype(np.uint8)
    s16, m16 = s[..., 0].astype(np.float16), m[..., 0].astype(np.float16)
    deq = (q.astype(np.float32) * s + m).reshape(M, K)
    lo, hi = q[:, :, :32], q[:, :, 32:]
    packed = (lo | (hi << 4)).astype(np.uint8).reshape(M, K // 2)
    blob = pad64(packed.tobytes()) + pad64(s16.tobytes()) + pad64(m16.tobytes())
    return blob, deq


def _q4_fit_w(g, wt, s, m, iters=4):
    """weighted version of _q4_fit: minimise sum_k wt_k (s*q_k + m - w_k)^2 per group (wt broadcast over rows)"""
    for _ in range(iters):
        with np.errstate(divide="ignore", invalid="ignore"):
            q = np.where(s > 0, np.rint((g - m) / s), 0.0)
        q = np.clip(q, 0, 15)
        sw = wt.sum(-1, keepdims=True)
        sq, sg = (wt * q).sum(-1, keepdims=True), (wt * g).sum(-1, keepdims=True)
        sqq, sqg = (wt * q * q).sum(-1, keepdims=True), (wt * q * g).sum(-1, keepdims=True)
        den = sw * sqq - sq * sq
        ok = den > 0
        s_new = np.where(ok, (sw * sqg - sq * sg) / np.where(ok, den, 1), s)
        m_new = np.where(ok, (sg - s_new * sq) / sw, m)
        good = s_new > 0
        s, m = np.where(good, s_new, s), np.where(good, m_new, m)
    s = s.astype(np.float16).astype(np.float32)
    m = m.astype(np.float16).astype(np.float32)
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(s > 0, np.rint((g - m) / s), 0.0)
    q = np.clip(q, 0, 15)
    err = ((q * s + m - g) ** 2 * wt).sum(-1, keepdims=True)
    return s, m, q, err


def quant_q4_aw(w, imp, alpha=1.0):
    """Activation-aware Q4G64 (phase 17). SAME storage format as quant_q4 (codes + f16 scale/min per 64-group);
    only the choice of scale/min differs: each group minimises the expected output error
        E[(x . (w - w^))^2] ~= sum_k E[x_k^2] (w_k - w^_k)^2      (diagonal approximation)
    with E[x_k^2] measured on calibration data (tools/vz_calib_awq.py). imp: [K] mean squares of the input columns."""
    M, K = w.shape
    g = w.reshape(M, K // GROUP, GROUP).astype(np.float32)
    wt = np.asarray(imp, dtype=np.float64).reshape(1, K // GROUP, GROUP) ** alpha    # alpha < 1 softens the weighting
    wt = wt / max(float(wt.mean()), 1e-30) + 1e-3                    # normalise; tiny floor keeps every column fitted
    wt = wt.astype(np.float32)
    mn, mx = g.min(axis=2, keepdims=True), g.max(axis=2, keepdims=True)
    best = None
    for shrink in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7):
        c, h = (mx + mn) / 2, (mx - mn) / 2 * shrink
        s0, m0 = 2 * h / 15.0, c - h
        s, m, q, err = _q4_fit_w(g, wt, np.where(s0 > 0, s0, 0.0), m0)
        if best is None:
            best = [s, m, q, err]
        else:
            sel = err < best[3]
            for i, v in enumerate((s, m, q, err)):
                best[i] = np.where(sel, v, best[i])
    s, m, q, _ = best
    q = q.astype(np.uint8)
    s16, m16 = s[..., 0].astype(np.float16), m[..., 0].astype(np.float16)
    deq = (q.astype(np.float32) * s + m).reshape(M, K)
    lo, hi = q[:, :, :32], q[:, :, 32:]
    packed = (lo | (hi << 4)).astype(np.uint8).reshape(M, K // 2)
    blob = pad64(packed.tobytes()) + pad64(s16.tobytes()) + pad64(m16.tobytes())
    return blob, deq


_GPTQ_U = {}


def quant_q4_gptq(w, H, imp=None, damp=0.01, alpha=1.0):
    """S7: error-feedback Q4G64 (GPTQ-style), SAME storage format and kernel as quant_q4.
    Columns are quantised left to right; the rounding error of column j, divided by the j-th diagonal of the upper
    Cholesky factor U of H^-1, is fed back into the not-yet-quantised columns (W[:, j+1:] -= e U[j, j+1:]), which
    minimises ||X (W - W^)^T||^2 for the calibration inputs X with H = X^T X / n. Each 64-group's f16 scale/min is
    chosen when the group is reached (on the error-updated weights) by the weighted fit of quant_q4_aw with clipping
    search (shrink 1.0 .. 0.7), weights = the input mean squares `imp` (expert-specific when given) else diag(H)."""
    M, K = w.shape
    W = w.astype(np.float64).copy()
    key = (id(H), damp)
    if key not in _GPTQ_U:                 # experts of one layer share H: factor it once
        Hd = np.asarray(H, dtype=np.float64).copy()
        dead = np.diag(Hd) <= 0
        Hd[dead, dead] = 1.0
        Hd += np.eye(K) * damp * float(np.mean(np.diag(Hd)))
        if len(_GPTQ_U) >= 4:              # gate/up and down of the same layer alternate: keep a few factors
            _GPTQ_U.pop(next(iter(_GPTQ_U)))
        _GPTQ_U[key] = (np.linalg.cholesky(np.linalg.inv(Hd)).T, dead, np.diag(Hd).copy(), H)   # upper: H^-1 = U^T U
    U, dead, hdiag, _ = _GPTQ_U[key]
    W[:, dead] = 0.0
    wdiag = np.asarray(imp if imp is not None else hdiag, dtype=np.float64) ** alpha
    wdiag = wdiag / max(float(wdiag.mean()), 1e-30) + 1e-3
    Q = np.zeros((M, K), np.uint8)
    S = np.zeros((M, K // GROUP), np.float32)
    Mn = np.zeros((M, K // GROUP), np.float32)
    deq = np.zeros((M, K), np.float32)
    for g0 in range(0, K, GROUP):
        g1 = g0 + GROUP
        gw = W[:, g0:g1].astype(np.float32)[:, None, :]
        wt = wdiag[g0:g1].astype(np.float32)[None, None, :]
        mn, mx = gw.min(axis=2, keepdims=True), gw.max(axis=2, keepdims=True)
        best = None
        for shrink in (1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7):
            c, hh = (mx + mn) / 2, (mx - mn) / 2 * shrink
            s0, m0 = 2 * hh / 15.0, c - hh
            sc, mm, _, err = _q4_fit_w(gw, wt, np.where(s0 > 0, s0, 0.0), m0)
            if best is None:
                best = [sc, mm, err]
            else:
                sel = err < best[2]
                best = [np.where(sel, sc, best[0]), np.where(sel, mm, best[1]), np.where(sel, err, best[2])]
        sc, mm = best[0][:, 0, 0].astype(np.float64), best[1][:, 0, 0].astype(np.float64)
        S[:, g0 // GROUP], Mn[:, g0 // GROUP] = sc, mm
        E = np.zeros((M, GROUP))
        for j in range(g0, g1):
            col = W[:, j]
            with np.errstate(divide="ignore", invalid="ignore"):
                q = np.where(sc > 0, np.rint((col - mm) / sc), 0.0)
            q = np.clip(q, 0, 15)
            dq = q * sc + mm
            Q[:, j], deq[:, j] = q.astype(np.uint8), dq
            e = (col - dq) / U[j, j]
            E[:, j - g0] = e
            if j + 1 < g1:
                W[:, j + 1:g1] -= np.outer(e, U[j, j + 1:g1])
        if g1 < K:
            W[:, g1:] -= E @ U[g0:g1, g1:]
    qg = Q.reshape(M, K // GROUP, GROUP)
    lo, hi = qg[:, :, :32], qg[:, :, 32:]
    packed = (lo | (hi << 4)).astype(np.uint8).reshape(M, K // 2)
    blob = pad64(packed.tobytes()) + pad64(S.astype(np.float16).tobytes()) + pad64(Mn.astype(np.float16).tobytes())
    return blob, deq


class GptqStats:
    """S7: maps a VZM matrix name to (Gram matrix H, per-column weights) from tools/vz_calib_hess.py (None -> AWQ/plain)"""

    def __init__(self, path, min_rows=32, skip=("lm_head",)):
        z = np.load(path)
        self.H = {k[:-2]: z[k] for k in z.files if k.endswith("|H")}
        self.ms = {k[:-3]: z[k] for k in z.files if k.endswith("|ms")}
        self.n = {k[:-2]: int(z[k]) for k in z.files if k.endswith("|n")}
        self.min_rows, self.skip = min_rows, set(skip)

    def __call__(self, vz):
        if vz in self.skip or not vz.startswith("blk."):
            return None
        p = vz.split(".")
        l = p[1]
        if p[2] in ("wq", "wk", "wv"):
            return self.H.get(f"blk.{l}.attn_in"), None
        if p[2] == "wo":
            return self.H.get(f"blk.{l}.wo_in"), None
        if p[2] in ("w_gate", "w_up"):
            return self.H.get(f"blk.{l}.ffn_in"), None
        if p[2] == "w_down":
            return self.H.get(f"blk.{l}.down_in"), None
        if p[2] == "exp":
            e = p[3]
            Hk, dk = (f"blk.{l}.ffn_in", f"blk.{l}.exp.{e}.x") if p[4] in ("w_gate", "w_up") else (f"blk.{l}.exph", f"blk.{l}.exp.{e}.h")
            Hm = self.H.get(Hk)
            if Hm is None:
                return None
            imp = None
            if dk in self.ms:                       # expert-specific diagonal, blended with H's when few rows
                n = self.n.get(dk, 0)
                a = n / (n + self.min_rows)
                imp = a * self.ms[dk] + (1 - a) * np.diag(Hm)
            return Hm, imp
        return None


class AwqStats:
    """maps a VZM matrix name to the mean-square vector of its input (None -> plain quant_q4)"""

    ALPHA_DOWN = 0.5      # w_down inputs: softer weighting (chosen on held-out activations, docs/QUANTIZATION_REPORT.md)

    def alpha(self, vz):
        return self.ALPHA_DOWN if vz.endswith("w_down") else 1.0

    def __init__(self, path, min_rows=32):
        z = np.load(path)
        self.ms = {k[:-3]: z[k] for k in z.files if k.endswith("|ms")}
        self.n = {k[:-2]: int(z[k]) for k in z.files if k.endswith("|n")}
        self.min_rows = min_rows

    def _blend(self, key, fallback):
        """per-expert statistics blended with the layer's when the expert saw few rows"""
        if key not in self.ms:
            return self.ms.get(fallback)
        n = self.n.get(key, 0)
        a = n / (n + self.min_rows)
        fb = self.ms.get(fallback)
        return self.ms[key] if fb is None else a * self.ms[key] + (1 - a) * fb

    def __call__(self, vz):
        import re
        p = vz.split(".")
        if vz == "lm_head":
            return self.ms.get("head_in")
        if not vz.startswith("blk."):
            return None
        l = p[1]
        if p[2] in ("wq", "wk", "wv"):
            return self.ms.get(f"blk.{l}.attn_in")
        if p[2] == "wo":
            return self.ms.get(f"blk.{l}.wo_in")
        if p[2] in ("w_gate", "w_up"):
            return self.ms.get(f"blk.{l}.ffn_in")
        if p[2] == "w_down":
            return self.ms.get(f"blk.{l}.down_in")
        if p[2] == "exp":
            e = p[3]
            if p[4] in ("w_gate", "w_up"):
                return self._blend(f"blk.{l}.exp.{e}.x", f"blk.{l}.ffn_in")
            if p[4] == "w_down":
                if not hasattr(self, "_hmean"):
                    self._hmean = {}
                if l not in self._hmean:
                    hs = [v for k, v in self.ms.items() if re.fullmatch(rf"blk\.{l}\.exp\.\d+\.h", k)]
                    self._hmean[l] = np.mean(hs, axis=0) if hs else None
                key = f"blk.{l}.exp.{e}.h"
                if key not in self.ms:
                    return self._hmean[l]
                n = self.n.get(key, 0)
                a = n / (n + self.min_rows)
                return a * self.ms[key] + (1 - a) * self._hmean[l] if self._hmean[l] is not None else self.ms[key]
        return None


def quant_q8(w):
    M, K = w.shape
    g = w.reshape(M, K // GROUP, GROUP)
    s16 = (np.abs(g).max(axis=2) / 127.0).astype(np.float16)
    s = s16.astype(np.float32)[..., None]
    with np.errstate(divide="ignore", invalid="ignore"):
        q = np.where(s > 0, np.rint(g / s), 0.0)
    q = np.clip(q, -127, 127)
    codes = (q + 128).astype(np.uint8).reshape(M, K)
    m16 = (-128.0 * s16.astype(np.float32)).astype(np.float16)
    deq = (q * s).reshape(M, K).astype(np.float32)
    blob = pad64(codes.tobytes()) + pad64(s16.tobytes()) + pad64(m16.tobytes())
    return blob, deq


# --------------------------------------------------------------------------- MXFP4 (S3)
# OCP Microscaling (MX) v1.0: blocks of 32 FP4 E2M1 elements + one E8M0 scale 2^(e-127) (e = 255 -> NaN).
E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def quant_mxfp4(w):
    """fp32 [M][K] -> (blob, dequantised fp32). Shared exponent = floor(log2(block amax)) - 2 (E2M1 emax), clamped to
    [-127, 127]; elements rounded to the nearest E2M1 value (ties to the even code), saturating at +-6.
    Blob: codes u8[M][K/2] (element 2i = low nibble) | pad64 | e8 u8[M][K/32] | pad64."""
    w = np.asarray(w, dtype=np.float32)
    M, K = w.shape
    if K % MX_BLOCK:
        raise ValueError(f"K={K} not a multiple of {MX_BLOCK}")
    b = w.astype(np.float64).reshape(M, K // MX_BLOCK, MX_BLOCK)
    amax = np.abs(b).max(axis=2)
    with np.errstate(divide="ignore"):
        se = np.where(amax > 0, np.floor(np.log2(np.where(amax > 0, amax, 1.0))) - 2, -127)
    se = np.clip(se, -127, 127).astype(np.int32)
    v = b / np.ldexp(1.0, se)[..., None]
    mag = np.abs(E2M1[:8]).astype(np.float64)
    d = np.abs(np.abs(v)[..., None] - mag)                      # distance to each magnitude 0..6
    dmin = d.min(axis=-1, keepdims=True)
    tie = d == dmin
    even = tie & (np.arange(8) % 2 == 0)
    code = np.where(even.any(-1), even.argmax(-1), tie.argmax(-1)).astype(np.uint8)
    code |= ((v < 0) & (code > 0)).astype(np.uint8) << 3        # sign (no negative zero emitted)
    code = code.reshape(M, K)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).astype(np.uint8)
    e8 = (se + 127).astype(np.uint8)
    blob = pad64(packed.tobytes()) + pad64(e8.tobytes())
    return blob, dequant_mxfp4(blob, M, K)


def dequant_mxfp4(blob, M, K):
    """reference dequantisation (numpy, independent of the C kernel): e2m1[code] * 2^(e8 - 127), NaN for e8 = 255"""
    nw = M * K // 2
    p = np.frombuffer(blob, dtype=np.uint8, count=nw).reshape(M, K // 2)
    e8 = np.frombuffer(blob, dtype=np.uint8, count=M * K // MX_BLOCK, offset=padn(nw)).reshape(M, K // MX_BLOCK)
    code = np.empty((M, K), dtype=np.uint8)
    code[:, 0::2], code[:, 1::2] = p & 15, p >> 4
    sc = np.repeat(e8.astype(np.int32) - 127, MX_BLOCK, axis=1)
    out = np.ldexp(E2M1[code], sc).astype(np.float32)
    out[np.repeat(e8 == 255, MX_BLOCK, axis=1)] = np.nan
    return out


def mxfp4_from_blocks(blocks, scales):
    """Repack checkpoint-style MXFP4 tensors (blocks u8 [M, K/32, 16], scales u8 [M, K/32], element 2i in the low
    nibble, scale biased by 127 — the convention of the Hugging Face transformers gpt-oss converter) into a VZM blob
    WITHOUT re-quantisation. Not verified against a real MXFP4 checkpoint here (none is available)."""
    blocks, scales = np.asarray(blocks, dtype=np.uint8), np.asarray(scales, dtype=np.uint8)
    M, B = scales.shape
    if blocks.shape != (M, B, 16):
        raise ValueError(f"blocks shape {blocks.shape} != {(M, B, 16)}")
    return pad64(blocks.reshape(M, B * 16).tobytes()) + pad64(scales.tobytes())


def dequant(blob, dt, shape):
    """Reconstruct float32 weights from VZM bytes (used by --verify)."""
    if dt == DT_F32:
        return np.frombuffer(blob, dtype="<f4", count=int(np.prod(shape))).reshape(shape)
    if dt == DT_MXFP4:
        return dequant_mxfp4(blob, *shape)
    M, K = shape
    G = K // GROUP
    nw = M * K // 2 if dt == DT_Q4 else M * K
    off = nw + (-nw) % 64
    s = np.frombuffer(blob, dtype="<f2", count=M * G, offset=off).astype(np.float32).reshape(M, G, 1)
    off2 = off + M * G * 2 + (-(M * G * 2)) % 64
    m = np.frombuffer(blob, dtype="<f2", count=M * G, offset=off2).astype(np.float32).reshape(M, G, 1)
    if dt == DT_Q4:
        p = np.frombuffer(blob, dtype=np.uint8, count=nw).reshape(M, G, 32)
        q = np.concatenate([p & 15, p >> 4], axis=2).astype(np.float32)
    else:
        q = np.frombuffer(blob, dtype=np.uint8, count=nw).reshape(M, G, GROUP).astype(np.float32)
    return (q * s + m).reshape(M, K)


# --------------------------------------------------------------------------- writer

_LIB = None


def _native():
    global _LIB
    if _LIB is None:
        import ctypes
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "libvoidzero.so")
        _LIB = ctypes.CDLL(path)
        _LIB.vzm_checksum.restype = ctypes.c_uint64
        _LIB.vzm_checksum.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
    return _LIB


def checksum(buf: bytes) -> int:
    """FNV-1a-64 over little-endian 64-bit words (zero-padded). Computed by vzm_checksum() in the C
    library (build it first with `make`); the Python fallback below is the same definition."""
    try:
        return int(_native().vzm_checksum(buf, len(buf)))
    except OSError:
        pad = (-len(buf)) % 8
        h = FNV_OFF
        for w in np.frombuffer(buf + b"\0" * pad, dtype="<u8").tolist():
            h = ((h ^ w) * FNV_PRIME) & 0xFFFFFFFFFFFFFFFF
        return h


def build(model_dir, out, wtype, verify, simulate=None, overrides=(), awq=None, gptq=None):
    t0 = time.time()
    cfg = json.load(open(os.path.join(model_dir, "config.json")))
    mt = cfg.get("model_type")
    if mt not in ADAPTERS:
        sys.exit(f"unsupported model_type {mt!r}; supported: {list(ADAPTERS)}")
    ad = ADAPTERS[mt](cfg)
    files = open_model(model_dir)
    plan = ad.plan()

    # ---- completeness / shape checks
    expected = {o[1] for o in plan}
    missing = [hf for hf in expected if hf not in files]
    extra = [n for n in files if n not in expected and not ad.ignorable(n)]
    if missing or extra:
        sys.exit(f"weight set mismatch: missing={missing[:10]} unexpected={extra[:10]}")
    for vz, hf, shape, *_ in plan:
        got = tuple(files[hf].header[hf]["shape"])
        if got != shape:
            sys.exit(f"shape mismatch {hf}: file {got} expected {shape}")
        if len(shape) == 2 and shape[1] % GROUP:
            sys.exit(f"{hf}: K={shape[1]} not a multiple of {GROUP}")
    print(f"[import] {mt}: {len(plan)} tensors, all present, shapes OK ({time.time() - t0:.1f}s)")

    import re
    tmap = {"f32": DT_F32, "q8": DT_Q8, "q4": DT_Q4, "mxfp4": DT_MXFP4}
    dt_mat = tmap[wtype]
    rules = [(re.compile(p), tmap[t]) for p, t in overrides]

    def stored_type(vz, is_mat):
        if not is_mat or simulate:
            return DT_F32
        t = next((t for rx, t in rules if rx.fullmatch(vz)), dt_mat)
        if t == DT_MXFP4 and vz in ("tok_embd", "lm_head"):
            return DT_Q8                  # the engine keeps embedding / head in Q8G64 (MXFP4 is for linear weights)
        return t

    def nbytes(dt, shape):
        if dt == DT_F32:
            return padn(4 * int(np.prod(shape)))
        M, K = shape
        if dt == DT_MXFP4:
            return padn(M * K // 2) + padn(M * K // MX_BLOCK)
        G = K // GROUP
        return padn(M * K // 2 if dt == DT_Q4 else M * K) + 2 * padn(M * G * 2)

    # ---- pass 1: layout (sizes are known without quantising) -> constant memory for any model size
    n = len(plan)
    meta = {"format": "VZM", "version": VERSION, "arch": ad.name, "weight_type": DT_NAMES[dt_mat],
            "simulated_quant": simulate, "overrides": [list(o) for o in overrides],
            "group": GROUP, "source": os.path.abspath(model_dir), "config": cfg, "tensors": []}
    json_guess = len(json.dumps(meta, indent=1)) + n * 400 + 16384
    data_offset = 4096 + n * ENTRY + json_guess
    data_offset += (-data_offset) % 4096
    cur, prev_key, layout = data_offset, None, []
    for vz, hf, shape, is_mat, layer, key in plan:
        if key != prev_key and key != "G":
            cur += (-cur) % 4096          # every layer / expert block starts on a 4096 boundary
        prev_key = key
        dt = stored_type(vz, is_mat)
        layout.append((vz, hf, shape, is_mat, layer, dt, cur, nbytes(dt, shape)))
        cur += layout[-1][-1]
    end = cur + (-cur) % 4096

    # ---- pass 2: quantise + write tensor by tensor
    report, table = [], bytearray()
    with open(out, "wb") as f:
        f.truncate(end)
        for i, (vz, hf, shape, is_mat, layer, dt, off, nb) in enumerate(layout):
            w = files[hf].get(hf)
            q_t = next((t for rx, t in rules if rx.fullmatch(vz)), dt_mat) if is_mat else DT_F32
            if is_mat and simulate:
                # diagnostic: float32 weights equal to dequant(quant(w)) -> isolates weight-only error
                _, deq = (quant_q8 if q_t == DT_Q8 or simulate == "q8" else quant_q4)(w)
                blob = pad64(np.ascontiguousarray(deq, dtype="<f4").tobytes())
            elif dt == DT_Q4 and gptq is not None and gptq(vz) is not None:
                Hm, imp = gptq(vz)
                blob, deq = quant_q4_gptq(w, Hm, imp, alpha=0.5 if vz.endswith("w_down") else 1.0)
                meta.setdefault("gptq_tensors", 0)
                meta["gptq_tensors"] += 1
            elif dt == DT_Q4 and awq is not None and awq(vz) is not None:
                blob, deq = quant_q4_aw(w, awq(vz), awq.alpha(vz))
                meta.setdefault("awq_tensors", 0)
                meta["awq_tensors"] += 1
            elif dt == DT_MXFP4:
                blob, deq = quant_mxfp4(w)
            elif dt != DT_F32:
                blob, deq = (quant_q4 if dt == DT_Q4 else quant_q8)(w)
            else:
                blob, deq = pad64(np.ascontiguousarray(w, dtype="<f4").tobytes()), None
            if deq is not None:
                err = deq - w
                report.append((vz, float(np.sqrt((err ** 2).mean() / max((w ** 2).mean(), 1e-30))),
                               float(np.abs(err).max())))
            if len(blob) != nb:
                sys.exit(f"internal: size mismatch for {vz}: {len(blob)} != {nb}")
            ck = checksum(blob)
            shp = list(shape) + [0] * (4 - len(shape))
            table += struct.pack("<64sIIQQQQiIQQQ", vz.encode()[:63], dt, len(shape), *shp, layer, 0, off, nb, ck)
            table += b"\0" * (ENTRY - (len(table) % ENTRY or ENTRY))
            meta["tensors"].append({"name": vz, "hf": hf, "dtype": DT_NAMES[dt], "shape": list(shape),
                                    "layer": layer, "offset": off, "nbytes": nb, "fnv64": f"{ck:016x}"})
            f.seek(off)
            f.write(blob)
            if (i + 1) % 200 == 0:
                print(f"\r[import] {i + 1}/{n} tensors ({time.time() - t0:.0f}s)", end="", file=sys.stderr)
        js = json.dumps(meta, indent=1).encode()
        if 4096 + len(table) + len(js) > data_offset:
            sys.exit("internal: metadata region too small")
        h = ad.header_fields()
        hdr = struct.pack(HDR_FMT, MAGIC, VERSION, data_offset, 4096 + len(table), len(js),
                          h["arch"], dt_mat, n, h["n_layers"], h["d_model"], h["n_heads"], h["n_kv"],
                          h["head_dim"], h["d_ff"], h["vocab"], h["max_pos"], h["tie"],
                          h["rope_theta"], h["rms_eps"], h["qkv_bias"], h["bos"], h["eos"], GROUP,
                          h["n_experts"], h["top_k"], h["norm_topk"], h["qk_norm"], h["exp_ff"],
                          h.get("norm_type", 0), float(h.get("clip_qkv", 0.0)))
        f.seek(0)
        f.write(hdr)
        f.seek(4096)
        f.write(bytes(table))
        f.write(js)
    print(f"\n[import] wrote {out}: {end / 1e6:.1f} MB, weights={DT_NAMES[dt_mat]} ({time.time() - t0:.1f}s)")
    if report:
        rel = np.array([r[1] for r in report])
        worst = max(report, key=lambda r: r[1])
        print(f"[import] quantisation error (rel RMS) over {len(report)} matrices: "
              f"mean={rel.mean():.4f} max={worst[1]:.4f} ({worst[0]})")
    if verify:
        verify_file(out, model_dir)
    return report


def add_tensors(src, dst, extra):
    """S4/S5: copy VZM `src` to `dst` with extra F32 tensors appended (name -> numpy array, 1-D or 2-D [M][K]; layer -1).
    Used for test fixtures of operations whose weights the importer's adapters do not produce yet (e.g. MLA W_UK /
    W_UV, sigmoid-routing bias). Every original tensor and its offset stay unchanged."""
    import shutil
    shutil.copyfile(src, dst)
    with open(dst, "r+b") as f:
        hdr = bytearray(f.read(4096))
        v = list(struct.unpack_from(HDR_FMT, hdr))
        data_offset, table_end, json_len, n = v[2], v[3], v[4], v[7]
        f.seek(4096)
        table = bytearray(f.read(n * ENTRY))
        meta = json.loads(f.read(json_len))
        f.seek(0, 2)
        cur = f.tell()
        cur += (-cur) % 4096
        for name, arr in extra.items():
            if isinstance(arr, tuple):              # (dtype, blob bytes, shape): an already-encoded matrix (e.g. MXFP4)
                dt, blob, shape = arr
                shape = tuple(shape)
            else:
                a = np.ascontiguousarray(arr, dtype="<f4")
                if a.ndim not in (1, 2):
                    raise ValueError(f"{name}: 1-D or 2-D only")
                dt, blob, shape = DT_F32, pad64(a.tobytes()), a.shape
            ck = checksum(blob)
            shp = list(shape) + [0] * (4 - len(shape))
            table += struct.pack("<64sIIQQQQiIQQQ", name.encode()[:63], dt, len(shape), *shp, -1, 0, cur, len(blob), ck)
            table += b"\0" * (ENTRY - (len(table) % ENTRY or ENTRY))
            meta["tensors"].append({"name": name, "hf": None, "dtype": DT_NAMES[dt], "shape": list(shape), "layer": -1,
                                    "offset": cur, "nbytes": len(blob), "fnv64": f"{ck:016x}"})
            f.seek(cur)
            f.write(blob)
            cur += len(blob)
            cur += (-cur) % 4096
        f.truncate(cur)
        js = json.dumps(meta, indent=1).encode()
        if 4096 + len(table) + len(js) > data_offset:
            raise ValueError("metadata region of the VZM is too small for the extra tensors")
        v[3], v[4], v[7] = 4096 + len(table), len(js), n + len(extra)
        struct.pack_into(HDR_FMT, hdr, 0, *v)
        f.seek(0)
        f.write(bytes(hdr))
        f.seek(4096)
        f.write(bytes(table))
        f.write(js)


def read_vzm(path):
    with open(path, "rb") as f:
        hdr = f.read(4096)
        v = struct.unpack_from(HDR_FMT, hdr)
        if v[0] != MAGIC:
            sys.exit("not a VZM v1 file")
        data_offset, table_end, json_len, n = v[2], v[3], v[4], v[7]
        f.seek(4096)
        table = f.read(n * ENTRY)
        meta = json.loads(f.read(json_len))
    ents = []
    for i in range(n):
        e = struct.unpack_from("<64sIIQQQQiIQQQ", table, i * ENTRY)
        ents.append(dict(name=e[0].rstrip(b"\0").decode(), dtype=e[1], shape=tuple(e[3:3 + e[2]]),
                         layer=e[7], offset=e[9], nbytes=e[10], fnv=e[11]))
    return meta, ents


def verify_file(path, model_dir):
    """Re-read the VZM file, check every checksum, dequantise every tensor and compare with source."""
    t0 = time.time()
    meta, ents = read_vzm(path)
    files = open_model(model_dir)
    hf_of = {t["name"]: t["hf"] for t in meta["tensors"]}
    mm = np.memmap(path, dtype=np.uint8, mode="r")
    bad, worst = 0, (0.0, "")
    for e in ents:
        blob = bytes(mm[e["offset"]:e["offset"] + e["nbytes"]])
        if checksum(blob) != e["fnv"]:
            print(f"[verify] CHECKSUM MISMATCH {e['name']}")
            bad += 1
            continue
        w = files[hf_of[e["name"]]].get(hf_of[e["name"]])
        r = dequant(blob, e["dtype"], e["shape"])
        if e["dtype"] == DT_F32:
            if not np.array_equal(r, w):
                print(f"[verify] F32 MISMATCH {e['name']}")
                bad += 1
        else:
            # exact reconstruction: re-quantise the source deterministically and compare bit-for-bit
            _, expect = {DT_Q4: quant_q4, DT_Q8: quant_q8, DT_MXFP4: quant_mxfp4}[e["dtype"]](w)
            if not np.array_equal(r, expect):
                print(f"[verify] RECONSTRUCTION MISMATCH {e['name']}")
                bad += 1
            rel = float(np.sqrt(((r - w) ** 2).mean() / max((w ** 2).mean(), 1e-30)))
            worst = max(worst, (rel, e["name"]))
    print(f"[verify] {len(ents)} tensors: checksums + bit-exact reconstruction, {bad} failures; "
          f"quantisation error vs source (rel RMS, informative) worst={worst[0]:.4f} {worst[1]} "
          f"({time.time() - t0:.1f}s)")
    if bad:
        sys.exit(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("model_dir")
    ap.add_argument("out")
    ap.add_argument("--wtype", choices=["f32", "q8", "q4", "mxfp4"], default="q4")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--simulate", choices=["q8", "q4"], help="store dequantised weights as f32 (diagnostic)")
    ap.add_argument("--gptq-stats", help="S7: Gram matrices (tools/vz_calib_hess.py): error-feedback Q4 (same format)")
    ap.add_argument("--awq-stats", help="activation statistics (tools/vz_calib_awq.py): activation-aware Q4 scale/min choice")
    ap.add_argument("--override", action="append", default=[], metavar="REGEX=TYPE",
                    help="per-tensor weight type, e.g. 'tok_embd=q8' (mixed precision)")
    a = ap.parse_args()
    ovr = [tuple(o.rsplit("=", 1)) for o in a.override]
    if a.simulate and a.wtype != "f32":
        sys.exit("--simulate requires --wtype f32")
    build(a.model_dir, a.out, a.wtype, a.verify and not a.simulate, a.simulate, ovr,
          awq=AwqStats(a.awq_stats) if a.awq_stats else None, gptq=GptqStats(a.gptq_stats) if a.gptq_stats else None)
