#!/usr/bin/env python3
"""VOID ZERO — execution of the REAL Kimi K3.1 model (moonshotai/Kimi-K3.1-Pro, text decoder, 93 layers, 896 experts)
with weights streamed from the checkpoint (tools/vz_kimi_hub.py) — no conversion of the 1.56 TB checkpoint to disk,
no substitute weights.

Execution path (CPU, labelled MEASURED-CPU):
  * every Kimi-specific operation runs in the VOID C kernels (build/libvoidzero.so): vz_k_conv (short causal conv +
    SiLU, rolling state), vz_k_l2norm, vz_k_gate (lower-bounded KDA gate), vz_linattn (gated delta rule, recurrent
    state), vz_k_rmsnorm_gated, vz_k_layernorm + vz_dsa_select (DSA indexer, top-2048), vz_mla_sparse (MLA over the
    latent cache), vz_route_sigmoid (sigmoid + correction bias, renormalised top-16 of 896), vz_k_situ_mul,
    vz_k_attn_res (block attention residuals);
  * the routed experts run in the VOID runtime's MXFP4 matmul (vz_matmul on a VZ_DT_MXFP4 tensor made from the
    checkpoint's packed bytes + E8M0 scales, tools/vz_kimi.repack_mxfp4 — byte copy, no requantisation);
  * BF16 weights (attention, shared experts, dense MLP, router, latent projections, LM head) are widened to fp32
    exactly and multiplied in fp32 (numpy / BLAS), in row blocks so a layer never needs more than its BF16 bytes.
Operation order and constants follow vLLM commit 9ec9eff2 (vllm/models/kimi_k3/nvidia/model.py, kda.py, dsa.py) and
config.json of the pinned checkpoint revision; see docs/VOID_ZERO_KIMI_K3_1_EXECUTION_REPORT.md.
"""
import concurrent.futures as cf
import ctypes as C
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import vz_kimi as VK  # noqa: E402
import vz_kimi_hub as HUB  # noqa: E402
import vz_lib  # noqa: E402

LIB = vz_lib.lib()
fp, ip = C.POINTER(C.c_float), C.POINTER(C.c_int32)
LIB.vz_linattn.argtypes = [C.c_int] * 4 + [fp] * 6 + [C.c_int, fp]
LIB.vz_dsa_select.argtypes = [C.c_int, C.c_int, fp, fp, fp, C.c_int, C.c_int, C.c_int, ip, ip]
LIB.vz_route_sigmoid.argtypes = [C.c_int] * 3 + [fp, fp, C.c_int, C.c_int, C.c_int, C.c_float, ip, fp]
LIB.vz_k_situ_mul.argtypes = [C.c_int, fp, fp, C.c_float, C.c_float, fp]
LIB.vz_k_conv.argtypes = [C.c_int] * 3 + [fp, fp, fp, fp]
LIB.vz_k_gate.argtypes = [C.c_int] * 3 + [fp, fp, fp, C.c_float, fp]
LIB.vz_k_l2norm.argtypes = [C.c_int] * 3 + [fp, C.c_float]
LIB.vz_k_rmsnorm_gated.argtypes = [C.c_int] * 3 + [fp, fp, fp, C.c_float, fp]
LIB.vz_k_layernorm.argtypes = [C.c_int, C.c_int, fp, fp, fp, C.c_float, fp]
LIB.vz_k_attn_res.argtypes = [C.c_int] * 3 + [fp, fp, fp, C.c_int, C.c_int, fp, fp, fp, C.c_float, C.c_float, fp]
LIB.vz_mla_sparse.argtypes = [C.c_int] * 5 + [fp] * 5 + [ip, ip, C.c_int, C.c_int, C.c_int, C.c_float, fp]


class VzTensor(C.Structure):
    _fields_ = [("dtype", C.c_int), ("M", C.c_int), ("K", C.c_int), ("w", C.c_void_p), ("scale", C.c_void_p),
                ("mins", C.c_void_p), ("e8", C.c_void_p)]


# the tensor pointer is declared c_void_p (callers pass C.byref(VzTensor)): LIB is the process-wide handle shared with
# vz_lib / other tests, which use their own Tensor struct classes; a POINTER(VzTensor) argtype would reject theirs.
LIB.vz_tensor_from_blob.argtypes = [C.c_void_p, C.c_int, C.c_void_p, C.c_int, C.c_int]
LIB.vz_matmul.argtypes = [C.c_void_p, fp, C.c_int, fp]
LIB.vz_matmul.restype = None

PFX = "language_model.model."
CFG_PATH = os.path.join(ROOT, "results", "final", "kimi_k31_pro_config.json")


def P(a):
    return None if a is None else a.ctypes.data_as(ip if a.dtype == np.int32 else fp)


def chk(rc, name):
    if rc:
        raise RuntimeError(f"{name} failed ({rc})")


def bf16(u):
    """uint16 BF16 bits -> float32 (exact)"""
    return (u.astype(np.uint32) << 16).view(np.float32)


class MX:
    """one MXFP4 weight [M][K] as a VOID VZ_DT_MXFP4 tensor (checkpoint bytes, no requantisation)"""

    def __init__(self, packed, scale):
        """zero-copy (SPEED-B3): the kernel reads the checkpoint's code and E8M0 arrays where they are; the tensor
        descriptor points at both (the same bytes VK.repack_mxfp4 would concatenate, so results are identical)"""
        self.M, self.K = packed.shape[0], packed.shape[1] * 2
        self.codes = np.ascontiguousarray(packed, np.uint8)
        self.e8 = np.ascontiguousarray(scale, np.uint8)
        if self.e8.shape != (self.M, self.K // 32):
            raise ValueError(f"scale shape {self.e8.shape} does not match codes {packed.shape}")
        self.blob = self.codes                       # kept for callers that read .blob / .nbytes
        self.t = VzTensor()
        chk(LIB.vz_tensor_from_blob(C.byref(self.t), VK.DT_MXFP4, self.codes.ctypes.data, self.M, self.K), "mxfp4 tensor")
        self.t.e8 = self.e8.ctypes.data

    def __call__(self, x):
        x = np.ascontiguousarray(x, np.float32)
        y = np.empty((x.shape[0], self.M), np.float32)
        LIB.vz_matmul(C.byref(self.t), P(x), x.shape[0], P(y))
        return y


class KimiReal:
    def __init__(self, hub=None, cfg_path=CFG_PATH, max_seq=256, trace=None, capture_mla=False, async_experts=True,
                 expert_chunk=4, draft_experts=None, admission=None):
        self.capture_mla = capture_mla
        # S25 VOID PREFETCH: when `admission` (vz_prefetch_admission.PrefetchAdmission) is given, layer l's routed experts
        # are predicted at the START of layer l (layer l's own router on its attention input) and the admitted ones are
        # fetched while attention runs.  Budget = measured attention time x measured expert link rate - dense bytes still
        # in flight; unused prefetches not yet started are cancelled at routing time.  Outputs stay bit-identical.
        self.admission = admission
        assert admission is None or async_experts, "prefetch admission needs the async expert path"
        self.pf, self.pf_rank = {}, {}
        self.ew = dict(win={}, bw=None, eb=None, dense={})
        # VOID TOKEN DRAFTER (expert-sparse self-draft): when set, the router still computes and RECORDS the full top-k
        # (routing capture = prediction of the verify pass's experts) but only the draft_experts highest-weight experts
        # of each token are computed, their weights rescaled to the full top-k weight sum.  Changes outputs: draft only.
        self.draft_experts = None if draft_experts is None else int(draft_experts)
        self.par = None                     # VOID MASSIVE PARALLEL expert engine (tools/vz_parallel_exec.py) when set
        # S19: routed-expert weights are fetched on their own pool as soon as routing is known (overlapping the MoE
        # latent projection, the shared expert and the next layer's dense prefetch on hub.bg) and computed chunk by
        # chunk as they arrive.  Accumulation order is unchanged, so results are bit-identical to the blocking path.
        self.async_experts, self.expert_chunk = bool(async_experts), max(1, int(expert_chunk))
        self.xbg = cf.ThreadPoolExecutor(2) if self.async_experts else None
        self.hub = hub or HUB.KimiHub()
        tc = json.load(open(cfg_path))["text_config"]
        self.c = tc
        self.L = tc["num_hidden_layers"]
        self.d = tc["hidden_size"]
        self.eps = float(tc["rms_norm_eps"])
        la = tc["linear_attn_config"]
        self.full = {x - 1 for x in la["full_attn_layers"]}                 # config lists are 1-based
        assert {x - 1 for x in la["kda_layers"]} | self.full == set(range(self.L))
        self.kH, self.kD, self.kW, self.lb = la["num_heads"], la["head_dim"], la["short_conv_kernel_size"], float(la["gate_lower_bound"])
        self.H, self.dn, self.dr, self.dv = tc["num_attention_heads"], tc["qk_nope_head_dim"], tc["qk_rope_head_dim"], tc["v_head_dim"]
        self.r, self.ql = tc["kv_lora_rank"], tc["q_lora_rank"]
        ds = tc["dsa_config"]
        self.HI, self.dI, self.topk = ds["index_num_heads"], ds["index_head_dim"], ds["index_topk"]
        assert {x - 1 for x in ds["dsa_layers"]} == self.full and ds["index_rope_dim"] == 0
        self.E, self.k = tc["num_experts"], tc["num_experts_per_token"]
        self.lat = tc["routed_expert_hidden_size"]
        self.blk = tc["attn_res_block_size"]
        self.nb = -(-self.L // self.blk)
        self.beta, self.lbeta = float(tc["activation_situ_beta"]), float(tc["activation_situ_linear_beta"])
        assert tc["mla_use_nope"] and tc["mla_use_output_gate"] and tc["moe_router_activation_func"] == "sigmoid"
        assert tc["num_expert_group"] == 1 and tc["topk_group"] == 1 and tc["moe_renormalize"]
        self.rscale = float(tc["routed_scaling_factor"])
        self.max_seq = max_seq
        self.trace = trace if trace is not None else []
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        pk = self.kH * self.kD
        self.pos = 0
        self.conv = {l: np.zeros((3 * pk, self.kW - 1), np.float32) for l in range(self.L) if l not in self.full}
        self.S = {l: np.zeros((self.kH, self.kD, self.kD), np.float32) for l in range(self.L) if l not in self.full}
        self.cache = {l: dict(c=np.zeros((self.max_seq, self.r), np.float32), kr=np.zeros((self.max_seq, self.dr), np.float32),
                              kI=np.zeros((self.max_seq, self.dI), np.float32)) for l in self.full}
        self.routes = {}
        self.sel = {}
        self.router_logits, self.router_bias = {}, {}
        self.mla_cap = {}

    # ------------------------------------------------------------------ VOID RESUME (directive f): execution checkpoint
    STATE_VERSION = 1

    def state_dict(self):
        """Everything the next forward depends on (weights excluded): position, KDA conv tail + recurrent state per
        KDA layer, MLA latent / rope-key / DSA index-key cache rows [0, pos) per MLA layer.  Diagnostics (routes, router
        logits) are not computation state and are not saved."""
        d = {"version": np.array(self.STATE_VERSION), "pos": np.array(self.pos)}
        for l, v in getattr(self, "conv", {}).items():
            d[f"conv_{l}"] = v
        for l, v in getattr(self, "S", {}).items():
            d[f"S_{l}"] = v
        for l, c in getattr(self, "cache", {}).items():
            for k, v in c.items():
                d[f"cache_{l}_{k}"] = v[:self.pos]
        return d

    def load_state_dict(self, d):
        if int(d["version"]) != self.STATE_VERSION:
            raise ValueError("checkpoint state version %s != %s" % (int(d["version"]), self.STATE_VERSION))
        pos = int(d["pos"])
        want = {f"conv_{l}" for l in self.conv} | {f"S_{l}" for l in self.S} | \
               {f"cache_{l}_{k}" for l, c in self.cache.items() for k in c}
        have = set(d) - {"version", "pos"}
        if want != have:
            raise ValueError("checkpoint layers do not match this model (missing %d, extra %d)" %
                             (len(want - have), len(have - want)))
        for l in self.cache:
            if pos > self.cache[l]["c"].shape[0]:
                raise ValueError("checkpoint position %d exceeds max_seq %d" % (pos, self.cache[l]["c"].shape[0]))
        for l in self.conv:
            if d[f"conv_{l}"].shape != self.conv[l].shape or d[f"S_{l}"].shape != self.S[l].shape:
                raise ValueError("checkpoint KDA state shape mismatch at layer %d" % l)
        for l in self.conv:
            self.conv[l][...] = d[f"conv_{l}"]
            self.S[l][...] = d[f"S_{l}"]
        for l, c in self.cache.items():
            for k in c:
                c[k][:pos] = d[f"cache_{l}_{k}"]
                c[k][pos:] = 0
        self.pos = pos

    def save_state(self, path, meta=None, keep=2):
        """Atomic checkpoint with ONE commit point.  The state goes to <path>.<pos>.npz (written, fsynced); then the
        pointer <path>.json {file, sha256, pos, meta} is replaced atomically (os.replace).  A crash before the replace
        leaves the previous checkpoint valid; older state files beyond the last `keep` are pruned (runtime files only)."""
        import glob
        import hashlib
        data = "%s.%d.npz" % (path, self.pos)
        with open(data + ".tmp", "wb") as f:
            np.savez(f, **self.state_dict())
            f.flush()
            os.fsync(f.fileno())
        os.replace(data + ".tmp", data)
        h = hashlib.sha256(open(data, "rb").read()).hexdigest()
        mj = dict(meta or {}, file=os.path.basename(data), sha256=h, pos=int(self.pos), state_version=self.STATE_VERSION)
        with open(path + ".json.tmp", "w") as f:
            json.dump(mj, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(path + ".json.tmp", path + ".json")                   # commit
        old = sorted(glob.glob(glob.escape(path) + ".*.npz"), key=os.path.getmtime)
        for o in old[:-keep] if keep else []:
            if os.path.basename(o) != mj["file"]:
                os.remove(o)
        return mj

    def load_state(self, path):
        """Read the committed pointer, verify the state file's SHA-256, restore; returns the saved meta."""
        import hashlib
        mj = json.load(open(path + ".json"))
        data = os.path.join(os.path.dirname(os.path.abspath(path)), mj["file"])
        if hashlib.sha256(open(data, "rb").read()).hexdigest() != mj["sha256"]:
            raise ValueError("checkpoint %s is corrupt (SHA-256 mismatch)" % data)
        with np.load(data, allow_pickle=False) as z:
            self.load_state_dict({k: z[k] for k in z.files})
        return mj

    # ------------------------------------------------------------------ weights
    def layer_names(self, l):
        p = f"{PFX}layers.{l}."
        n = [p + x + ".weight" for x in ("input_layernorm", "post_attention_layernorm", "self_attention_res_norm",
                                         "self_attention_res_proj", "mlp_res_norm", "mlp_res_proj")]
        a = p + "self_attn."
        if l in self.full:
            n += [a + x + ".weight" for x in ("q_a_proj", "q_a_layernorm", "q_b_proj", "kv_a_proj_with_mqa", "kv_a_layernorm",
                                              "kv_b_proj", "indexer.wq_b", "indexer.wk", "indexer.k_norm",
                                              "indexer.weights_proj", "g_proj", "o_proj")]
            n.append(a + "indexer.k_norm.bias")
        else:
            n += [a + x + ".weight" for x in ("q_proj", "k_proj", "v_proj", "g_proj", "q_conv1d", "k_conv1d", "v_conv1d",
                                              "f_a_proj", "f_b_proj", "b_proj", "o_norm", "o_proj")]
            n += [a + "A_log", a + "dt_bias"]
        if l == 0:
            n += [p + f"mlp.{x}_proj.weight" for x in ("gate", "up", "down")]
        else:
            m = p + "block_sparse_moe."
            n += [m + "gate.weight", m + "gate.e_score_correction_bias", m + "routed_expert_down_proj.weight",
                  m + "routed_expert_norm.weight", m + "routed_expert_up_proj.weight"]
            n += [m + f"shared_experts.{x}_proj.weight" for x in ("gate", "up", "down")]
        return n

    def fetch(self, names):
        """{short name: array}; BF16 matrices stay as uint16 bits (widened block by block in mm), vectors -> fp32"""
        raw = self.hub.raw_many(names)
        out = {}
        for n, d in raw.items():
            t = self.hub.info(n)
            if t["dtype"] == "BF16":
                u = np.frombuffer(d, "<u2").reshape(t["shape"])
                out[n] = u if (len(t["shape"]) == 2 and t["shape"][0] > 1) else bf16(u).reshape(-1)
            else:
                out[n] = self.hub.decode_bytes(n, d)
        return out

    # ------------------------------------------------------------------ primitives
    BF16_KERNEL = False                 # X1 VOID NEURAL SHORTCUT: BF16 weights read in place by vz_matmul_bf16

    @staticmethod
    def mm(x, w, rows=2048):
        """x [T][K] fp32 @ w^T; w = BF16 bits [M][K] (uint16) or fp32 [M][K]"""
        x = np.ascontiguousarray(x, np.float32)
        if w.dtype == np.float32:
            return np.ascontiguousarray(x @ w.T)
        if KimiReal.BF16_KERNEL and w.dtype == np.uint16 and w.shape[1] % 16 == 0:
            w = np.ascontiguousarray(w)
            y = np.empty((x.shape[0], w.shape[0]), np.float32)
            chk(LIB.vz_matmul_bf16(P(w), w.shape[0], w.shape[1], P(x), x.shape[0], P(y)), "matmul_bf16")
            return y
        y = np.empty((x.shape[0], w.shape[0]), np.float32)
        for a in range(0, w.shape[0], rows):
            y[:, a:a + rows] = x @ bf16(w[a:a + rows]).T
        return y

    def rms(self, x, w, eps=None):
        x = x.astype(np.float32)
        e = np.float32(self.eps if eps is None else eps)
        return (x / np.sqrt((x * x).mean(-1, keepdims=True) + e) * w).astype(np.float32)

    def situ(self, g, u):
        g, u = np.ascontiguousarray(g, np.float32), np.ascontiguousarray(u, np.float32)
        out = np.empty_like(g)
        chk(LIB.vz_k_situ_mul(g.size, P(g), P(u), self.beta, self.lbeta, P(out)), "situ")
        return out

    def attn_res(self, prefix, delta, blocks, nblk, widx, nw, qw, ow, oeps):
        T, d = prefix.shape
        out = np.empty_like(prefix)
        chk(LIB.vz_k_attn_res(T, d, blocks.shape[1], P(np.ascontiguousarray(prefix)),
                              P(None if delta is None else np.ascontiguousarray(delta)), P(blocks), nblk, widx,
                              P(nw), P(qw), P(ow), self.eps, oeps, P(out)), "attn_res")
        return out

    # ------------------------------------------------------------------ attention
    def kda(self, l, x, W):
        a = f"{PFX}layers.{l}.self_attn."
        T, H, D = x.shape[0], self.kH, self.kD
        pk = H * D
        qkv = np.ascontiguousarray(np.concatenate([self.mm(x, W[a + "q_proj.weight"]), self.mm(x, W[a + "k_proj.weight"]),
                                                   self.mm(x, W[a + "v_proj.weight"])], 1))
        cw = np.ascontiguousarray(np.concatenate([W[a + f"{z}_conv1d.weight"].reshape(pk, self.kW) for z in "qkv"], 0))
        y = np.empty_like(qkv)
        snap = getattr(self, "snap", None)
        if snap is not None and T > 1:                       # VOID MULTI-TOKEN: per-token conv state snapshots
            snap.setdefault(l, {})["conv"] = []
            for t in range(T):
                yt = np.empty((1, 3 * pk), np.float32)
                chk(LIB.vz_k_conv(1, 3 * pk, self.kW, P(np.ascontiguousarray(qkv[t:t + 1])), P(cw), P(self.conv[l]),
                                  P(yt)), "conv")
                y[t] = yt[0]
                snap[l]["conv"].append(self.conv[l].copy())
        else:
            chk(LIB.vz_k_conv(T, 3 * pk, self.kW, P(qkv), P(cw), P(self.conv[l]), P(y)), "conv")
        q, k, v = (np.ascontiguousarray(y[:, i * pk:(i + 1) * pk]) for i in range(3))
        chk(LIB.vz_k_l2norm(T, H, D, P(q), 1e-6), "l2q")
        chk(LIB.vz_k_l2norm(T, H, D, P(k), 1e-6), "l2k")
        q *= np.float32(D ** -0.5)
        gin = np.ascontiguousarray(self.mm(self.mm(x, W[a + "f_a_proj.weight"]), W[a + "f_b_proj.weight"]))
        g = np.empty_like(gin)
        A_log = np.ascontiguousarray(W[a + "A_log"].reshape(-1)[:H])           # stored padded to 128; vLLM narrows to H
        chk(LIB.vz_k_gate(T, H, D, P(gin), P(A_log), P(np.ascontiguousarray(W[a + "dt_bias"])), self.lb, P(g)), "gate")
        beta = np.ascontiguousarray(1.0 / (1.0 + np.exp(-self.mm(x, W[a + "b_proj.weight"]))), np.float32)
        o = np.empty((T, pk), np.float32)
        if snap is not None and T > 1:                       # per-token recurrent-state snapshots (rollback points)
            snap[l]["S"] = []
            for t in range(T):
                ot = np.empty((1, pk), np.float32)
                sl = lambda z: np.ascontiguousarray(z[t:t + 1])  # noqa: E731
                chk(LIB.vz_linattn(H, D, D, 1, P(self.S[l]), P(sl(q)), P(sl(k)), P(sl(v)), P(sl(g)), P(sl(beta)), 1,
                                   P(ot)), "linattn")
                o[t] = ot[0]
                snap[l]["S"].append(self.S[l].copy())
        else:
            chk(LIB.vz_linattn(H, D, D, 1, P(self.S[l]), P(q), P(k), P(v), P(g), P(beta), T, P(o)), "linattn")
        og = np.ascontiguousarray(self.mm(x, W[a + "g_proj.weight"]))
        on = np.empty_like(o)
        chk(LIB.vz_k_rmsnorm_gated(T, H, D, P(o), P(og), P(np.ascontiguousarray(W[a + "o_norm.weight"])), self.eps, P(on)),
            "o_norm")
        return self.mm(on, W[a + "o_proj.weight"])

    def kda_graph(self, l, x, W, workers=2):
        """X2/X5: the KDA block of kda() as a dependency graph (same operations, same order inside each op)."""
        import vz_dyn_exec as DX
        a = f"{PFX}layers.{l}.self_attn."
        T, H, D = x.shape[0], self.kH, self.kD
        pk = H * D
        g = DX.Graph()
        mm = self.mm
        for z in "qkv":
            g.add(z, lambda z=z: mm(x, W[a + f"{z}_proj.weight"]))
        g.add("fa", lambda: mm(x, W[a + "f_a_proj.weight"]))
        g.add("fb", lambda fa: np.ascontiguousarray(mm(fa, W[a + "f_b_proj.weight"])), "fa")
        g.add("beta", lambda: np.ascontiguousarray(1.0 / (1.0 + np.exp(-mm(x, W[a + "b_proj.weight"]))), np.float32))
        g.add("og", lambda: np.ascontiguousarray(mm(x, W[a + "g_proj.weight"])))

        def conv(q, k, v):
            qkv = np.ascontiguousarray(np.concatenate([q, k, v], 1))
            cw = np.ascontiguousarray(np.concatenate([W[a + f"{z}_conv1d.weight"].reshape(pk, self.kW) for z in "qkv"], 0))
            y = np.empty_like(qkv)
            chk(LIB.vz_k_conv(T, 3 * pk, self.kW, P(qkv), P(cw), P(self.conv[l]), P(y)), "conv")
            q2, k2, v2 = (np.ascontiguousarray(y[:, i * pk:(i + 1) * pk]) for i in range(3))
            chk(LIB.vz_k_l2norm(T, H, D, P(q2), 1e-6), "l2q")
            chk(LIB.vz_k_l2norm(T, H, D, P(k2), 1e-6), "l2k")
            q2 *= np.float32(D ** -0.5)
            return q2, k2, v2
        g.add("conv", conv, "q", "k", "v")

        def gate(gin):
            gg = np.empty_like(gin)
            A_log = np.ascontiguousarray(W[a + "A_log"].reshape(-1)[:H])
            chk(LIB.vz_k_gate(T, H, D, P(gin), P(A_log), P(np.ascontiguousarray(W[a + "dt_bias"])), self.lb, P(gg)),
                "gate")
            return gg
        g.add("gate", gate, "fb")

        def lin(c, gg, beta):
            q, k, v = c
            o = np.empty((T, pk), np.float32)
            chk(LIB.vz_linattn(H, D, D, 1, P(self.S[l]), P(q), P(k), P(v), P(gg), P(beta), T, P(o)), "linattn")
            return o
        g.add("linattn", lin, "conv", "gate", "beta")

        def onorm(o, og):
            on = np.empty_like(o)
            chk(LIB.vz_k_rmsnorm_gated(T, H, D, P(o), P(og), P(np.ascontiguousarray(W[a + "o_norm.weight"])), self.eps,
                                       P(on)), "o_norm")
            return on
        g.add("onorm", onorm, "linattn", "og")
        g.add("o", lambda on: mm(on, W[a + "o_proj.weight"]), "onorm")
        vals, tm = DX.run(g, workers)
        self.graph_stats = getattr(self, "graph_stats", [])
        self.graph_stats.append(dict(layer=l, T=T, **{k: v for k, v in tm.items() if k != "node_s"},
                                     node_s={k: round(v, 5) for k, v in tm["node_s"].items()}))
        return vals["o"]

    def mla(self, l, x, W):
        a = f"{PFX}layers.{l}.self_attn."
        cc = self.cache[l]
        T, H, pos = x.shape[0], self.H, self.pos
        if pos + T > self.max_seq:
            raise ValueError("max_seq exceeded")
        qa = self.rms(self.mm(x, W[a + "q_a_proj.weight"]), W[a + "q_a_layernorm.weight"])
        q = np.ascontiguousarray(self.mm(qa, W[a + "q_b_proj.weight"]))               # [T][H*(dn+dr)], NoPE
        kva = self.mm(x, W[a + "kv_a_proj_with_mqa.weight"])
        cc["c"][pos:pos + T] = self.rms(kva[:, :self.r], W[a + "kv_a_layernorm.weight"])
        cc["kr"][pos:pos + T] = kva[:, self.r:]
        dc = getattr(self, "derived", None)          # X1: compute-ready residency of the absorbed MLA matrices
        if dc is not None and l in dc:
            Wuk, Wuv = dc[l]
        else:
            kvb = bf16(W[a + "kv_b_proj.weight"]).reshape(H, self.dn + self.dv, self.r)
            Wuk = np.ascontiguousarray(kvb[:, :self.dn].reshape(H * self.dn, self.r))
            Wuv = np.ascontiguousarray(kvb[:, self.dn:].reshape(H * self.dv, self.r))
            if dc is not None:
                dc[l] = (Wuk, Wuv)
        qI = np.ascontiguousarray(self.mm(qa, W[a + "indexer.wq_b.weight"]))
        kraw = np.ascontiguousarray(self.mm(x, W[a + "indexer.wk.weight"]))
        kI = np.empty_like(kraw)
        chk(LIB.vz_k_layernorm(T, self.dI, P(kraw), P(W[a + "indexer.k_norm.weight"]), P(W[a + "indexer.k_norm.bias"]),
                               self.eps, P(kI)), "index k norm")
        cc["kI"][pos:pos + T] = kI
        wI = np.ascontiguousarray(self.mm(x, W[a + "indexer.weights_proj.weight"]) * np.float32(self.dI ** -0.5 * self.HI ** -0.5))
        K = min(self.topk, pos + T)
        sel = np.empty((T, K), np.int32)
        nsel = np.empty(T, np.int32)
        chk(LIB.vz_dsa_select(self.HI, self.dI, P(qI), P(wI), P(cc["kI"]), pos, T, K, P(sel), P(nsel)), "dsa select")
        out = np.empty((T, H * self.dv), np.float32)
        chk(LIB.vz_mla_sparse(H, self.dn, self.dr, self.dv, self.r, P(q), P(cc["c"]), P(cc["kr"]), P(Wuk), P(Wuv),
                              P(sel), P(nsel), K, pos, T, np.float32((self.dn + self.dr) ** -0.5), P(out)), "mla")
        self.sel[l] = [int(nsel[t]) for t in range(T)]
        if self.capture_mla:                                   # per-head q / K / V for the HDL attention replay
            n = pos + T
            self.mla_cap[(l, pos)] = dict(q=q.copy(), kn=(cc["c"][:n] @ Wuk.T).astype(np.float32),
                                          v=(cc["c"][:n] @ Wuv.T).astype(np.float32), kr=cc["kr"][:n].copy(),
                                          out=out.copy(), sel=sel.copy(), nsel=nsel.copy())
        gate = 1.0 / (1.0 + np.exp(-self.mm(x, W[a + "g_proj.weight"])))
        return self.mm((out * gate).astype(np.float32), W[a + "o_proj.weight"])

    # ------------------------------------------------------------------ FFN
    def expert_names(self, l, es):
        m = f"{PFX}layers.{l}.block_sparse_moe."
        return [m + f"experts.{e}.{w}.weight_{z}" for e in es for w in ("w1", "w2", "w3") for z in ("packed", "scale")]

    @staticmethod
    def _ewma(old, new, a=0.3):
        return new if old is None else (1 - a) * old + a * new

    def issue_prefetch(self, l, h, W, dense_pending, st):
        """S25: rank layer l's experts with its real router on the attention input h, admit within the link budget."""
        kind = "MLA" if l in self.full else "KDA"
        m = f"{PFX}layers.{l}.block_sparse_moe."
        win, bw, eb = self.ew["win"].get(kind), self.ew["bw"], self.ew["eb"]
        st["pf_slots"] = 0
        if win is None or bw is None or eb is None:                  # nothing measured yet: learn first, no prefetch
            st["pf_issued"] = 0
            self.pf_rank.pop(l, None)
            return
        lg = self.mm(h, W[m + "gate.weight"])
        sc = 1.0 / (1.0 + np.exp(-lg)) + np.asarray(W[m + "gate.e_score_correction_bias"], np.float32)[None, :]
        ranked = [int(e) for e in np.argsort(-sc.max(0), kind="stable")[:64]]
        backlog = self.ew["dense"].get("next", 0.0) if dense_pending else 0.0
        slots = max(0, int(np.floor((bw * win - backlog) / eb + 1e-9)))
        iss = self.admission.admit_n(ranked, slots)
        self.pf_rank[l] = ranked
        self.pf[l] = {e: self.xbg.submit(self.fetch, self.expert_names(l, [e])) for e in iss}
        st["pf_slots"], st["pf_issued"] = slots, len(iss)

    def ffn(self, l, x, W, st):
        p = f"{PFX}layers.{l}."
        if l == 0:
            return self.mm(self.situ(self.mm(x, W[p + "mlp.gate_proj.weight"]), self.mm(x, W[p + "mlp.up_proj.weight"])),
                           W[p + "mlp.down_proj.weight"])
        m = p + "block_sparse_moe."
        T = x.shape[0]
        lg = np.ascontiguousarray(self.mm(x, W[m + "gate.weight"]))                    # fp32 router logits
        ids = np.empty((T, self.k), np.int32)
        wt = np.empty((T, self.k), np.float32)
        chk(LIB.vz_route_sigmoid(T, self.E, self.k, P(lg), P(np.ascontiguousarray(W[m + "gate.e_score_correction_bias"])),
                                 1, 1, 1, self.rscale, P(ids), P(wt)), "route")
        self.routes[(l, self.pos)] = dict(ids=ids.tolist(), w=wt.tolist())
        for t in range(T):                                                              # per position, for the HDL ROUTE replay
            self.router_logits[(l, self.pos + t)] = (lg[t].copy(), ids[t].copy(), wt[t].copy())
        self.router_bias[l] = np.ascontiguousarray(W[m + "gate.e_score_correction_bias"], np.float32).copy()
        if getattr(self, "admission", None) is not None and l in self.pf_rank:
            self.admission.observe(self.pf_rank.pop(l), set(int(e) for e in ids.reshape(-1)))
        dk = getattr(self, "draft_experts", None)
        if dk is not None and dk < self.k:
            keep = np.argsort(-wt, axis=1, kind="stable")[:, :dk]
            tot = wt.sum(1, keepdims=True)
            ids = np.take_along_axis(ids, keep, 1)
            wk = np.take_along_axis(wt, keep, 1)
            wt = (wk * (tot / np.maximum(wk.sum(1, keepdims=True), 1e-30))).astype(np.float32)
        uniq = sorted(set(int(e) for e in ids.reshape(-1)))
        def names(es):
            return [m + f"experts.{e}.{w}.weight_{z}" for e in es for w in ("w1", "w2", "w3") for z in ("packed", "scale")]
        st["experts"] = len(uniq)
        t0 = time.time()
        if self.async_experts:
            pf = self.pf.pop(l, {}) if hasattr(self, "pf") else {}
            hit = [e for e in uniq if e in pf]
            rest = [e for e in uniq if e not in pf]
            canc = wasted = 0
            for e, f in pf.items():
                if e not in uniq:
                    if f.cancel():
                        canc += 1
                    else:
                        wasted += 1                                                 # fetched (or fetching) for nothing
            if pf:
                st.update(pf_hits=len(hit), pf_cancelled=canc, pf_wasted=wasted)
            chunks = [[e] for e in hit] + [rest[i:i + self.expert_chunk] for i in range(0, len(rest), self.expert_chunk)]
            futs = [pf[e] for e in hit] + [self.xbg.submit(self.fetch, names(c)) for c in chunks[len(hit):]]
            done_t = []
            for f in futs:
                f.add_done_callback(lambda _f: done_t.append(time.time()))
        else:
            chunks, futs = [uniq], None
            EW0 = self.fetch(names(uniq))                                           # blocking (pre-S19) path
        blk = time.time() - t0
        st["expert_issue_s"] = round(time.time() - t0, 3)
        tov = time.time()
        lat = self.mm(x, W[m + "routed_expert_down_proj.weight"])                       # [T][3584]
        shared = self.mm(self.situ(self.mm(x, W[m + "shared_experts.gate_proj.weight"]),
                                   self.mm(x, W[m + "shared_experts.up_proj.weight"])), W[m + "shared_experts.down_proj.weight"])
        st["overlap_compute_s"] = round(time.time() - tov, 3)
        acc = np.zeros((T, self.lat), np.float32)
        wait, comp, nb = 0.0, 0.0, 0
        hs = {}                                                                         # expert -> (token slots, output)
        # S19b: consume chunks in ARRIVAL order (whichever fetch lands first is computed first) but reduce in the
        # canonical expert order below, so the fp32 sums are performed in exactly the same order -> bit-identical.
        order = (cf.as_completed(futs) if futs is not None else [None])
        idx = {f: i for i, f in enumerate(futs)} if futs is not None else {None: 0}
        it = iter(order)
        while True:
            tw = time.time()
            try:
                f = next(it)
            except StopIteration:
                break
            EW = f.result() if f is not None else EW0
            wait += time.time() - tw
            nb += int(sum(v.nbytes for v in EW.values()))
            tc = time.time()
            par = getattr(self, "par", None)                       # VOID MASSIVE PARALLEL: shard-parallel experts
            if par is not None:
                items = []
                for e in chunks[idx[f]]:
                    b = m + f"experts.{e}."
                    tk = [(t, j) for t in range(T) for j in range(ids.shape[1]) if ids[t, j] == e]
                    items.append((e, np.ascontiguousarray(lat[[t for t, _ in tk]]),
                                  *(EW[b + f"{w}.weight_{z}"] for w in ("w1", "w3", "w2") for z in ("packed", "scale"))))
                    hs[e] = (tk, None)
                ys = par.experts(MX, self.situ, items)
                for e in ys:
                    hs[e] = (hs[e][0], ys[e])
            for e in ([] if par is not None else chunks[idx[f]]):
                b = m + f"experts.{e}."
                w1 = MX(EW[b + "w1.weight_packed"], EW[b + "w1.weight_scale"])
                w3 = MX(EW[b + "w3.weight_packed"], EW[b + "w3.weight_scale"])
                w2 = MX(EW[b + "w2.weight_packed"], EW[b + "w2.weight_scale"])
                tk = [(t, j) for t in range(T) for j in range(ids.shape[1]) if ids[t, j] == e]
                xs = lat[[t for t, _ in tk]]
                hs[e] = (tk, w2(self.situ(w1(xs), w3(xs))))
            comp += time.time() - tc
            del EW
        tc = time.time()
        for e in uniq:                                                                  # canonical reduction order
            tk, h = hs.pop(e)
            for i, (t, j) in enumerate(tk):
                acc[t] += wt[t, j] * h[i]
        comp += time.time() - tc
        if futs is not None and uniq and done_t and hasattr(self, "ew"):
            span = max(done_t) - t0
            fresh = nb if not pf else nb * len(rest) / max(len(uniq), 1)            # bytes moved after routing
            if span > 0.05 and fresh > 0:
                self.ew["bw"] = self._ewma(self.ew["bw"], fresh / span)
            self.ew["eb"] = self._ewma(self.ew["eb"], nb / len(uniq))
        st["expert_fetch_s"] = round(wait if futs is not None else blk, 2)            # time the compute thread waited
        st["expert_bytes"] = nb
        st["expert_compute_s"] = round(comp, 2)
        routed = self.mm(self.rms(acc, W[m + "routed_expert_norm.weight"]), W[m + "routed_expert_up_proj.weight"])
        return (routed + shared).astype(np.float32)

    # ------------------------------------------------------------------ VOID MULTI-TOKEN ENGINE
    def verify(self, tokens, stop_after=None):
        """One pass over tokens[0..T-1] at positions pos..pos+T-1 (T = 1 committed token + drafts), returning logits of
        EVERY position (or the hidden state with stop_after).  Records per-token KDA state / conv snapshots so that
        rollback(a) can keep only the first a tokens without recomputation."""
        self.snap, self.snap_pos, self.snap_T = {}, self.pos, len(tokens)
        try:
            return self.forward(tokens, logits_rows=list(range(len(tokens))), stop_after=stop_after)
        finally:
            self.snap_ready, self.snap_live = True, self.snap
            self.snap = None

    def rollback(self, a):
        """Keep the first a (1 <= a <= T) tokens of the last verify pass: KDA recurrent state and conv tail restored to
        the snapshot after token a, position reset (MLA / DSA cache rows beyond it are overwritten by later tokens)."""
        T = self.snap_T
        if not 1 <= a <= T:
            raise ValueError("rollback keeps 1..T tokens")
        if a < T:
            for l, d in self.snap_live.items():
                self.S[l][...] = d["S"][a - 1]
                self.conv[l][...] = d["conv"][a - 1]
        self.pos = self.snap_pos + a
        self.snap_live = None

    # ------------------------------------------------------------------ model
    def forward(self, tokens, logits_rows=None, dump=None, stop_after=None):
        """tokens (list of ids) at positions self.pos .. self.pos+T-1; returns logits [len(rows)][V] (default: last).
        dump: optional dict layer -> {'attn_in','attn_out','ffn_in','ffn_out'} filled for the layers listed in it."""
        T = len(tokens)
        t_all = time.time()
        prefix = self.hub.rows(PFX + "embed_tokens.weight", list(tokens)).astype(np.float32)
        blocks = np.zeros((T, self.nb, self.d), np.float32)
        hidden = None
        nxt = self.hub.bg.submit(self.fetch, self.layer_names(0))
        for l in range(self.L):
            st = dict(layer=l, kind="MLA/DSA" if l in self.full else "KDA", pos=self.pos, T=T)
            t0 = time.time()
            W = nxt.result()
            st["wait_s"] = round(time.time() - t0, 2)
            last = self.L if stop_after is None else stop_after
            if l + 1 < last:
                nxt = self.hub.bg.submit(self.fetch, self.layer_names(l + 1))
            st["dense_bytes"] = int(sum(v.nbytes for v in W.values()))
            t1 = time.time()
            p = f"{PFX}layers.{l}."
            wr = l % self.blk == 0
            h = self.attn_res(prefix, hidden, blocks, -(-l // self.blk), l // self.blk if wr else -1,
                              W[p + "self_attention_res_norm.weight"], W[p + "self_attention_res_proj.weight"],
                              W[p + "input_layernorm.weight"], self.eps)
            if self.admission is not None and l > 0:
                self.issue_prefetch(l, h, W, l + 1 < last and not nxt.done(), st)
            t_win = time.time()
            if l in self.full:
                a = self.mla(l, h, W)
            elif getattr(self, "kda_workers", 0) and getattr(self, "snap", None) is None:
                a = self.kda_graph(l, h, W, self.kda_workers)
            else:
                a = self.kda(l, h, W)
            if dump is not None and l in dump:
                dump[l].update(attn_in=h.copy(), attn_out=a.copy())
            if wr:
                prefix, delta = np.ascontiguousarray(a), None
            else:
                delta = np.ascontiguousarray(a)
            h = self.attn_res(prefix, delta, blocks, -(-l // self.blk) + int(wr), -1, W[p + "mlp_res_norm.weight"],
                              W[p + "mlp_res_proj.weight"], W[p + "post_attention_layernorm.weight"], self.eps)
            kind = "MLA" if l in self.full else "KDA"
            self.ew["win"][kind] = self._ewma(self.ew["win"].get(kind), time.time() - t_win)
            self.ew["dense"]["next"] = self._ewma(self.ew["dense"].get("next"), float(st["dense_bytes"]))
            hidden = np.ascontiguousarray(self.ffn(l, h, W, st))
            if dump is not None and l in dump:
                dump[l].update(ffn_in=h.copy(), ffn_out=hidden.copy())
            st["compute_s"] = round(time.time() - t1, 2)
            st["hidden_rms"] = float(np.sqrt((hidden.astype(np.float64) ** 2).mean()))
            st["finite"] = bool(np.isfinite(hidden).all())
            if not st["finite"]:
                raise FloatingPointError(f"layer {l}: non-finite hidden state")
            self.trace.append(st)
            del W
            if stop_after is not None and l + 1 >= stop_after:
                self.pos += T
                return hidden
        tl = time.time()
        Wf = self.fetch([PFX + "output_attn_res_norm.weight", PFX + "output_attn_res_proj.weight", PFX + "norm.weight"])
        x = self.attn_res(prefix, hidden, blocks, self.nb, -1, Wf[PFX + "output_attn_res_norm.weight"],
                          Wf[PFX + "output_attn_res_proj.weight"], None, 0.0)
        rows = [T - 1] if logits_rows is None else logits_rows
        xn = self.rms(x[rows], Wf[PFX + "norm.weight"])
        lm = self.fetch(["language_model.lm_head.weight"])["language_model.lm_head.weight"]
        logits = self.mm(xn, lm, rows=8192)
        del lm
        self.trace.append(dict(layer="lm_head", seconds=round(time.time() - tl, 1)))
        self.pos += T
        self.trace.append(dict(layer="forward", T=T, seconds=round(time.time() - t_all, 1), hub=self.hub.stats()))
        return logits


def rss_mb():
    try:
        for ln in open("/proc/self/status"):
            if ln.startswith("VmHWM"):
                return int(ln.split()[1]) // 1024
    except OSError:
        pass
    return -1
