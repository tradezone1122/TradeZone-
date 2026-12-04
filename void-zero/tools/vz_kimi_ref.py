#!/usr/bin/env python3
"""VOID ZERO — INDEPENDENT float64 reference for the first layers of the REAL Kimi K3.1 model.

Written separately from tools/vz_kimi_real.py and from the C kernels (no shared code apart from the streamed byte
reader): its own BF16 / MXFP4 decoding (E2M1 table, E8M0 scale, element 2i in the LOW nibble — the
compressed-tensors convention), explicit causal convolution, explicit gated delta rule (per-channel decay, state
update S = diag(exp g) S; S += k (beta (v - S^T k))^T), NON-absorbed dense MLA (k = W_uk c, v = W_uv c, causal
softmax — DSA selects every position while the sequence is shorter than index_topk = 2048), its own sigmoid routing
with correction bias, and AttnRes written from vLLM's kernel (attn_res.py). Everything in torch float64.
Definitions: vLLM commit 9ec9eff2 (model.py, kda.py, dsa.py, attn_res.py, activation.py) + config.json.
"""
import math
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
PFX = "language_model.model."
D64 = torch.float64
E2M1 = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=D64)


def t_bf16(d, shape):
    u = torch.frombuffer(bytearray(d), dtype=torch.int16).view(torch.bfloat16)
    return u.reshape(shape)


def dq_mxfp4(packed, scale):
    """packed u8 [M][K/2], scale u8 [M][K/32] -> float64 [M][K]"""
    p = torch.from_numpy(np.ascontiguousarray(packed)).to(torch.int64)
    nib = torch.stack([p & 15, p >> 4], -1).reshape(p.shape[0], -1)               # element 2i = low nibble
    mag = E2M1[nib & 7]
    val = torch.where((nib & 8) > 0, -mag, mag)
    s = torch.pow(2.0, torch.from_numpy(np.ascontiguousarray(scale)).to(D64) - 127.0)
    return (val.reshape(p.shape[0], -1, 32) * s[:, :, None]).reshape(p.shape[0], -1)


class Ref:
    def __init__(self, hub, cfg):
        self.hub, self.c = hub, cfg
        self.eps = float(cfg["rms_norm_eps"])
        la, ds = cfg["linear_attn_config"], cfg["dsa_config"]
        self.full = {x - 1 for x in la["full_attn_layers"]}
        self.kH, self.kD, self.kW, self.lb = la["num_heads"], la["head_dim"], la["short_conv_kernel_size"], float(la["gate_lower_bound"])
        self.H, self.dn, self.dr, self.dv, self.r = (cfg["num_attention_heads"], cfg["qk_nope_head_dim"], cfg["qk_rope_head_dim"],
                                                     cfg["v_head_dim"], cfg["kv_lora_rank"])
        self.HI, self.dI = ds["index_num_heads"], ds["index_head_dim"]
        self.E, self.k, self.blk = cfg["num_experts"], cfg["num_experts_per_token"], cfg["attn_res_block_size"]
        self.beta, self.lbeta = float(cfg["activation_situ_beta"]), float(cfg["activation_situ_linear_beta"])

    def W(self, names):
        raw = self.hub.raw_many(names)
        out = {}
        for n, d in raw.items():
            t = self.hub.info(n)
            if t["dtype"] == "BF16":
                out[n] = t_bf16(d, t["shape"])                       # kept bf16; widened to float64 per use
            elif t["dtype"] == "F32":
                out[n] = torch.from_numpy(np.frombuffer(d, "<f4").reshape(t["shape"]).copy()).to(D64)
            else:
                out[n] = np.frombuffer(d, np.uint8).reshape(t["shape"])
        return out

    @staticmethod
    def lin(x, w, rows=4096):
        return torch.cat([x @ w[a:a + rows].to(D64).T for a in range(0, w.shape[0], rows)], -1)

    def rms(self, x, w, eps=None):
        e = self.eps if eps is None else eps
        return x / torch.sqrt((x * x).mean(-1, keepdim=True) + e) * w.to(D64).reshape(-1)

    def situ(self, g, u):
        return self.beta * torch.tanh(g / self.beta) * torch.sigmoid(g) * (self.lbeta * torch.tanh(u / self.lbeta))

    def attn_res(self, prefix, delta, blocks, nblk, widx, nw, qw, ow, oeps):
        if delta is not None:
            prefix = prefix + delta
        if widx >= 0:
            blocks[widx] = prefix.clone()
        V = torch.stack([blocks[i] for i in range(nblk)] + [prefix])                      # [S][T][d]
        wq = nw.to(D64).reshape(-1) * qw.to(D64).reshape(-1)
        lg = (V * wq).sum(-1) / torch.sqrt((V * V).mean(-1) + self.eps)
        a = torch.softmax(lg, 0)
        mixed = (a[..., None] * V).sum(0)
        if ow is not None:
            mixed = mixed / torch.sqrt((mixed * mixed).mean(-1, keepdim=True) + oeps) * ow.to(D64).reshape(-1)
        return prefix, mixed

    def kda(self, l, x, W):
        a = f"{PFX}layers.{l}.self_attn."
        T, H, D = x.shape[0], self.kH, self.kD
        out = []
        for z in "qkv":
            y = self.lin(x, W[a + f"{z}_proj.weight"])                                 # [T][H*D]
            w = W[a + f"{z}_conv1d.weight"].reshape(H * D, self.kW)                    # causal depthwise, last tap = now
            pad = torch.cat([torch.zeros(self.kW - 1, H * D, dtype=D64), y], 0)
            c = sum(pad[j:j + T] * w[:, j] for j in range(self.kW))
            out.append(c * torch.sigmoid(c))                                           # SiLU
        q, k, v = (o.reshape(T, H, D) for o in out)
        q = q / torch.sqrt((q * q).sum(-1, keepdim=True) + 1e-6) * D ** -0.5
        k = k / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        gin = self.lin(self.lin(x, W[a + "f_a_proj.weight"]), W[a + "f_b_proj.weight"]) + W[a + "dt_bias"]
        A = torch.exp(W[a + "A_log"].reshape(-1)[:H])
        g = (self.lb * torch.sigmoid(A[None, :, None] * gin.reshape(T, H, D)))          # log decay per channel
        beta = torch.sigmoid(self.lin(x, W[a + "b_proj.weight"]))                       # [T][H]
        S = torch.zeros(H, D, D, dtype=D64)
        o = torch.empty(T, H, D, dtype=D64)
        for t in range(T):
            S = S * torch.exp(g[t])[:, :, None]                                         # decay rows (key dim)
            kv = torch.einsum("hk,hkv->hv", k[t], S)
            dlt = beta[t][:, None] * (v[t] - kv)
            S = S + torch.einsum("hk,hv->hkv", k[t], dlt)
            o[t] = torch.einsum("hk,hkv->hv", q[t], S)
        gate = self.lin(x, W[a + "g_proj.weight"]).reshape(T, H, D)
        on = o / torch.sqrt((o * o).mean(-1, keepdim=True) + self.eps) * W[a + "o_norm.weight"].reshape(-1)
        on = on * torch.sigmoid(gate)
        return self.lin(on.reshape(T, H * D), W[a + "o_proj.weight"])

    def mla(self, l, x, W):
        a = f"{PFX}layers.{l}.self_attn."
        T, H = x.shape[0], self.H
        qa = self.rms(self.lin(x, W[a + "q_a_proj.weight"]), W[a + "q_a_layernorm.weight"])
        q = self.lin(qa, W[a + "q_b_proj.weight"]).reshape(T, H, self.dn + self.dr)
        kva = self.lin(x, W[a + "kv_a_proj_with_mqa.weight"])
        c = self.rms(kva[:, :self.r], W[a + "kv_a_layernorm.weight"])
        kr = kva[:, self.r:]
        kvb = W[a + "kv_b_proj.weight"].to(D64).reshape(H, self.dn + self.dv, self.r)
        kn = torch.einsum("tr,hnr->thn", c, kvb[:, :self.dn])
        vv = torch.einsum("tr,hvr->thv", c, kvb[:, self.dn:])
        K = torch.cat([kn, kr[:, None, :].expand(T, H, self.dr)], -1)
        s = torch.einsum("thd,uhd->htu", q, K) * (self.dn + self.dr) ** -0.5
        s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool), 1)[None], float("-inf"))
        o = torch.einsum("htu,uhv->thv", torch.softmax(s, -1), vv).reshape(T, H * self.dv)
        gate = torch.sigmoid(self.lin(x, W[a + "g_proj.weight"]))
        return self.lin(o * gate, W[a + "o_proj.weight"])

    def ffn(self, l, x, W, info):
        p = f"{PFX}layers.{l}."
        if l == 0:
            return self.lin(self.situ(self.lin(x, W[p + "mlp.gate_proj.weight"]), self.lin(x, W[p + "mlp.up_proj.weight"])),
                            W[p + "mlp.down_proj.weight"])
        m = p + "block_sparse_moe."
        T = x.shape[0]
        s = torch.sigmoid(self.lin(x, W[m + "gate.weight"]))
        ch = s + W[m + "gate.e_score_correction_bias"]
        ids = torch.topk(ch, self.k, -1).indices
        wts = torch.gather(s, 1, ids)
        wts = wts / wts.sum(-1, keepdim=True) * float(self.c["routed_scaling_factor"])
        info[l] = ids.tolist()
        lat = self.lin(x, W[m + "routed_expert_down_proj.weight"])
        uniq = sorted(set(ids.reshape(-1).tolist()))
        EW = self.W([m + f"experts.{e}.{w}.weight_{z}" for e in uniq for w in ("w1", "w2", "w3") for z in ("packed", "scale")])
        acc = torch.zeros(T, lat.shape[1], dtype=D64)
        for e in uniq:
            b = m + f"experts.{e}."
            w1, w2, w3 = (dq_mxfp4(EW[b + f"{w}.weight_packed"], EW[b + f"{w}.weight_scale"]) for w in ("w1", "w2", "w3"))
            for t in range(T):
                for j in range(self.k):
                    if int(ids[t, j]) == e:
                        acc[t] += wts[t, j] * (self.situ(lat[t] @ w1.T, lat[t] @ w3.T) @ w2.T)
        routed = self.lin(self.rms(acc, W[m + "routed_expert_norm.weight"]), W[m + "routed_expert_up_proj.weight"])
        shared = self.lin(self.situ(self.lin(x, W[m + "shared_experts.gate_proj.weight"]),
                                    self.lin(x, W[m + "shared_experts.up_proj.weight"])), W[m + "shared_experts.down_proj.weight"])
        return routed + shared

    def forward_layers(self, tokens, names_fn, N):
        """first N layers on `tokens` at position 0; returns per-layer dicts of float64 tensors + routing"""
        emb = self.hub.info(PFX + "embed_tokens.weight")
        rb = emb["n"] // emb["shape"][0]
        import vz_kimi_hub as HUB
        prefix = torch.stack([t_bf16(HUB.http_range(emb["shard"], emb["off"] + i * rb, emb["off"] + (i + 1) * rb - 1),
                                     [emb["shape"][1]]).to(D64) for i in tokens])
        blocks, hidden, res, info = {}, None, [], {}
        for l in range(N):
            W = self.W(names_fn(l))
            p = f"{PFX}layers.{l}."
            wr = l % self.blk == 0
            prefix, h = self.attn_res(prefix, hidden, blocks, -(-l // self.blk), l // self.blk if wr else -1,
                                      W[p + "self_attention_res_norm.weight"], W[p + "self_attention_res_proj.weight"],
                                      W[p + "input_layernorm.weight"], self.eps)
            att = self.mla(l, h, W) if l in self.full else self.kda(l, h, W)
            if wr:
                prefix, delta = att, None
            else:
                delta = att
            prefix, h2 = self.attn_res(prefix, delta, blocks, -(-l // self.blk) + int(wr), -1, W[p + "mlp_res_norm.weight"],
                                       W[p + "mlp_res_proj.weight"], W[p + "post_attention_layernorm.weight"], self.eps)
            hidden = self.ffn(l, h2, W, info)
            res.append(dict(attn_in=h, attn_out=att, ffn_in=h2, ffn_out=hidden))
            del W
        return res, info
