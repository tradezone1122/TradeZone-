#!/usr/bin/env python3
"""VOID ZERO — S5: Kimi K3.1 Pro architecture adapter (text model). DOES NOT RUN THE MODEL.

What this provides, from the REAL public metadata of moonshotai/Kimi-K3.1-Pro (config.json, the safetensors index,
and safetensors headers read with HTTP range requests; no weights except one 6 MB expert slice for a format check):
  * KimiConfig  : config parser; per-layer kinds in 0-based indices (the config's full_attn_layers / kda_layers /
                  dsa_layers lists are 1-BASED: full_attn 4 is tensor layer 3 — established from the tensor index)
  * tensor_plan : every text tensor: HF name -> VZM name, source dtype, shape, VZM dtype, role
  * check_index / check_header : the plan against the real index (497 172 text tensors) and shard headers
  * repack_mxfp4: compressed-tensors "mxfp4-pack-quantized" (weight_packed u8 [M][K/2], weight_scale u8 [M][K/32])
                  -> VZ_DT_MXFP4 blob (byte copy + padding; no requantisation)
  * memory      : parameter / byte counts per category, bytes read per token, KV / state memory per context
  * program_plan: the VZX instruction sequence per layer kind, each op marked AVAILABLE / MISSING
Nothing here proves the model runs; see docs/S5_KIMI_ADAPTER.md for what is and is not supported.

    python3 tools/vz_kimi.py --config results/final/kimi_k31_pro_config.json --index results/s5/kimi_index_names.txt.gz \
        --headers results/s5/headers --out results/s5/kimi_adapter_report.json
"""
import argparse
import gzip
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
PFX = "language_model."
DT_F32, DT_Q8, DT_Q4, DT_MXFP4 = 0, 1, 2, 3


class KimiConfig:
    def __init__(self, j):
        t = j.get("text_config", j)
        self.raw = t
        self.L = t["num_hidden_layers"]
        self.d = t["hidden_size"]
        self.vocab = t["vocab_size"]
        self.dense_ff = t["intermediate_size"]
        self.first_dense = t["first_k_dense_replace"]
        self.E = t["num_experts"]
        self.topk = t["num_experts_per_token"]
        self.n_shared = t["num_shared_experts"]
        self.exp_ff = t["moe_intermediate_size"]
        self.latent = t["routed_expert_hidden_size"]
        self.router = t["moe_router_activation_func"]
        self.renorm = t["moe_renormalize"]
        self.scale = t["routed_scaling_factor"]
        self.n_group, self.topk_group = t["num_expert_group"], t["topk_group"]
        self.H = t["num_attention_heads"]
        self.q_lora, self.kv_lora = t["q_lora_rank"], t["kv_lora_rank"]
        self.dn, self.dr, self.dv = t["qk_nope_head_dim"], t["qk_rope_head_dim"], t["v_head_dim"]
        la = t["linear_attn_config"]
        self.kda_H, self.kda_hd, self.conv_k = la["num_heads"], la["head_dim"], la["short_conv_kernel_size"]
        ds = t["dsa_config"]
        self.idx_H, self.idx_hd, self.idx_topk = ds["index_num_heads"], ds["index_head_dim"], ds["index_topk"]
        self.act = t["hidden_act"]
        self.quant = t.get("quantization_config", {})
        # 1-based lists in the config -> 0-based tensor layers
        self.full_attn = sorted(x - 1 for x in la["full_attn_layers"])
        self.kda = sorted(x - 1 for x in la["kda_layers"])
        self.dsa = sorted(x - 1 for x in ds["dsa_layers"])
        if sorted(self.full_attn + self.kda) != list(range(self.L)):
            raise ValueError("full_attn_layers + kda_layers do not cover the layers exactly once")

    def attn_kind(self, l):
        return "mla" if l in self.full_attn else "kda"

    def ffn_kind(self, l):
        return "dense" if l < self.first_dense else "moe"


def tensor_plan(c):
    """yields dicts(hf, vz, src_dtype, shape, vz_dtype, role); expert MXFP4 tensors appear as one entry with
    hf = the base name (…w1) and parts weight_packed / weight_scale"""
    d, P = c.d, []

    def add(hf, vz, dt, shape, vdt, role):
        P.append(dict(hf=PFX + hf, vz=vz, src_dtype=dt, shape=list(shape), vz_dtype=vdt, role=role))

    add("model.embed_tokens.weight", "tok_embd", "BF16", (c.vocab, d), DT_Q8, "embedding")
    add("lm_head.weight", "lm_head", "BF16", (c.vocab, d), DT_Q8, "head")
    add("model.norm.weight", "out_norm", "BF16", (d,), DT_F32, "norm")
    add("model.output_attn_res_norm.weight", "out_res_norm", "BF16", (d,), DT_F32, "attn-residual (semantics unreviewed)")
    add("model.output_attn_res_proj.weight", "out_res_proj", "BF16", (1, d), DT_F32, "attn-residual (semantics unreviewed)")
    kq = c.kda_H * c.kda_hd
    for l in range(c.L):
        p, b = f"model.layers.{l}.", f"blk.{l}."
        for n, v in (("input_layernorm", "attn_norm"), ("post_attention_layernorm", "ffn_norm"),
                     ("self_attention_res_norm", "attn_res_norm"), ("mlp_res_norm", "mlp_res_norm")):
            add(p + n + ".weight", b + v, "BF16", (d,), DT_F32, "norm")
        add(p + "self_attention_res_proj.weight", b + "attn_res_proj", "BF16", (1, d), DT_F32, "attn-residual (semantics unreviewed)")
        add(p + "mlp_res_proj.weight", b + "mlp_res_proj", "BF16", (1, d), DT_F32, "attn-residual (semantics unreviewed)")
        a = p + "self_attn."
        add(a + "o_proj.weight", b + "wo", "BF16", (d, kq if c.attn_kind(l) == "kda" else c.H * c.dv), DT_Q8, "attention out")
        add(a + "g_proj.weight", b + "w_ogate", "BF16", (kq if c.attn_kind(l) == "kda" else c.H * c.dv, d), DT_Q8, "output gate")
        if c.attn_kind(l) == "kda":
            for n in ("q", "k", "v"):
                add(a + f"{n}_proj.weight", b + f"kda.w{n}", "BF16", (kq, d), DT_Q8, "KDA projection")
                add(a + f"{n}_conv1d.weight", b + f"kda.conv_{n}", "F32", (kq, 1, c.conv_k), DT_F32, "KDA short conv (MISSING op)")
            add(a + "b_proj.weight", b + "kda.w_beta", "BF16", (c.kda_H, d), DT_Q8, "KDA beta")
            add(a + "f_a_proj.weight", b + "kda.w_fa", "BF16", (c.kda_hd, d), DT_Q8, "KDA gate low-rank A")
            add(a + "f_b_proj.weight", b + "kda.w_fb", "BF16", (kq, c.kda_hd), DT_F32, "KDA gate low-rank B")
            add(a + "A_log", b + "kda.A_log", "F32", (c.kda_hd,), DT_F32, "KDA decay parameter")
            add(a + "dt_bias", b + "kda.dt_bias", "F32", (kq,), DT_F32, "KDA decay bias")
            add(a + "o_norm.weight", b + "kda.o_norm", "F32", (c.kda_hd,), DT_F32, "KDA output norm")
        else:
            add(a + "q_a_proj.weight", b + "mla.wq_a", "BF16", (c.q_lora, d), DT_Q8, "MLA q down")
            add(a + "q_a_layernorm.weight", b + "mla.q_a_norm", "BF16", (c.q_lora,), DT_F32, "norm")
            add(a + "q_b_proj.weight", b + "mla.wq_b", "BF16", (c.H * (c.dn + c.dr), c.q_lora), DT_Q8, "MLA q up")
            add(a + "kv_a_proj_with_mqa.weight", b + "mla.wkv_a", "BF16", (c.kv_lora + c.dr, d), DT_Q8, "MLA kv down + rope key")
            add(a + "kv_a_layernorm.weight", b + "mla.kv_a_norm", "BF16", (c.kv_lora,), DT_F32, "norm")
            add(a + "kv_b_proj.weight", b + "mla.wkv_b", "BF16", (c.H * (c.dn + c.dv), c.kv_lora), DT_F32,
                "MLA kv up -> split into W_UK [H*dn][r] / W_UV [H*dv][r] for VOP_MLA")
            if l in c.dsa:
                i = a + "indexer."
                add(i + "wq_b.weight", b + "dsa.wq", "BF16", (c.idx_H * c.idx_hd, c.q_lora), DT_Q8, "DSA indexer q")
                add(i + "wk.weight", b + "dsa.wk", "BF16", (c.idx_hd, d), DT_Q8, "DSA indexer k")
                add(i + "weights_proj.weight", b + "dsa.w_head", "BF16", (c.idx_H, d), DT_Q8, "DSA head weights")
                add(i + "k_norm.weight", b + "dsa.k_norm", "BF16", (c.idx_hd,), DT_F32, "layernorm")
                add(i + "k_norm.bias", b + "dsa.k_norm_b", "BF16", (c.idx_hd,), DT_F32, "layernorm")
        if c.ffn_kind(l) == "dense":
            for n, v, sh in (("gate_proj", "w_gate", (c.dense_ff, d)), ("up_proj", "w_up", (c.dense_ff, d)),
                             ("down_proj", "w_down", (d, c.dense_ff))):
                add(p + f"mlp.{n}.weight", b + v, "BF16", sh, DT_Q8, "dense MLP")
        else:
            m = p + "block_sparse_moe."
            add(m + "gate.weight", b + "router", "BF16", (c.E, d), DT_F32, "router (sigmoid)")
            add(m + "gate.e_score_correction_bias", b + "router_bias", "F32", (c.E,), DT_F32, "router correction bias")
            add(m + "routed_expert_down_proj.weight", b + "lat_down", "BF16", (c.latent, d), DT_Q8, "latent MoE in")
            add(m + "routed_expert_norm.weight", b + "lat_norm", "BF16", (c.latent,), DT_F32, "latent MoE norm")
            add(m + "routed_expert_up_proj.weight", b + "lat_up", "BF16", (d, c.latent), DT_Q8, "latent MoE out")
            sf = c.n_shared * c.exp_ff
            for n, v, sh in (("gate_proj", "w_gate", (sf, d)), ("up_proj", "w_up", (sf, d)), ("down_proj", "w_down", (d, sf))):
                add(m + f"shared_experts.{n}.weight", b + f"shexp.{v}", "BF16", sh, DT_Q8, "shared experts (2 fused)")
            for e in range(c.E):
                for w, v, sh in (("w1", "w_gate", (c.exp_ff, c.latent)), ("w3", "w_up", (c.exp_ff, c.latent)),
                                 ("w2", "w_down", (c.latent, c.exp_ff))):
                    P.append(dict(hf=PFX + m + f"experts.{e}.{w}", vz=b + f"exp.{e}.{v}", src_dtype="MXFP4", shape=list(sh),
                                  vz_dtype=DT_MXFP4, role="routed expert (MXFP4 pass-through)",
                                  parts={"weight_packed": ["U8", [sh[0], sh[1] // 2]], "weight_scale": ["U8", [sh[0], sh[1] // 32]]}))
    return P


def plan_names(plan):
    out = {}
    for e in plan:
        if "parts" in e:
            for k, (dt, sh) in e["parts"].items():
                out[e["hf"] + "." + k] = (dt, sh)
        else:
            out[e["hf"]] = (e["src_dtype"], e["shape"])
    return out


def check_index(plan, names):
    want = plan_names(plan)
    have = {n for n in names if n.startswith(PFX)}
    missing = sorted(set(want) - have)
    extra = sorted(have - set(want))
    return dict(planned=len(want), in_index=len(have), missing=missing[:20], n_missing=len(missing), extra=extra[:20], n_extra=len(extra))


def check_header(plan, hdr):
    want = plan_names(plan)
    n, bad = 0, []
    for k, v in hdr.items():
        if k == "__metadata__" or not k.startswith(PFX):
            continue
        if k not in want:
            bad.append((k, "not planned"))
            continue
        dt, sh = want[k]
        n += 1
        if v["dtype"] != dt or list(v["shape"]) != list(sh):
            bad.append((k, f"file {v['dtype']} {v['shape']} plan {dt} {sh}"))
    return dict(checked=n, mismatches=bad[:20], n_mismatches=len(bad))


def repack_mxfp4(packed, scale):
    """compressed-tensors MXFP4 (u8 [M][K/2] codes, element 2i in the LOW nibble as in compressed-tensors'
    pack_fp4_to_uint8; u8 [M][K/32] E8M0 scales) -> VZ_DT_MXFP4 blob: codes | pad64 | e8 (identical bytes)"""
    import vz_import as I
    packed, scale = np.ascontiguousarray(packed, np.uint8), np.ascontiguousarray(scale, np.uint8)
    M, Kh = packed.shape
    if scale.shape != (M, Kh * 2 // 32):
        raise ValueError(f"scale shape {scale.shape} does not match codes {packed.shape}")
    return I.pad64(packed.tobytes()) + I.pad64(scale.tobytes())


def memory(c, contexts=(4096, 131072, 1048576)):
    plan = tensor_plan(c)
    cat = {}
    for e in plan:
        n = int(np.prod(e["shape"]))
        k = "routed experts (MXFP4)" if e["vz_dtype"] == DT_MXFP4 else "embedding + head" if e["role"] in ("embedding", "head") else "other (BF16 in the checkpoint)"
        x = cat.setdefault(k, dict(params=0, bytes_checkpoint=0))
        x["params"] += n
        x["bytes_checkpoint"] += n // 2 + n // 32 if e["vz_dtype"] == DT_MXFP4 else n * (4 if e["src_dtype"] == "F32" else 2)
    moe_layers = sum(1 for l in range(c.L) if c.ffn_kind(l) == "moe")
    per_expert = 3 * c.latent * c.exp_ff
    active = c.topk * per_expert * moe_layers
    kda_state = len(c.kda) * c.kda_H * c.kda_hd * c.kda_hd * 4
    conv_state = len(c.kda) * 3 * c.kda_H * c.kda_hd * (c.conv_k - 1) * 4
    per_tok = len(c.full_attn) * (c.kv_lora + c.dr) * 4 + len(c.dsa) * c.idx_hd * 4
    return dict(categories=cat, total_params=sum(v["params"] for v in cat.values()),
                total_checkpoint_bytes=sum(v["bytes_checkpoint"] for v in cat.values()),
                routed_expert_params_read_per_token=active,
                routed_expert_bytes_read_per_token_mxfp4=active // 2 + active // 32,
                kda_state_bytes_f32=kda_state, kda_conv_state_bytes_f32=conv_state,
                cache_bytes_per_token_f32=per_tok,
                cache_and_state_bytes_f32={str(n): kda_state + conv_state + n * per_tok for n in contexts})


def program_plan(c):
    """VZX op sequence per layer kind with availability in this repository.
    AVAILABLE = VZX opcode in the runtime; KERNEL = C kernel in src/vz_kimi.c / src/vz_ops2.c, exercised end to end by
    tools/vz_kimi_prog.py (tiny random-weight Kimi-structure model, float64-checked) but NOT yet a VZX opcode of the
    runtime interpreter (src/vz_rt.c); MISSING = not implemented. Definitions: vLLM commit 9ec9eff2 (src/vz_kimi.c)."""
    A, K = "AVAILABLE", "KERNEL (src/vz_kimi.c, not a VZX opcode yet)"
    kda = [("AttnRes before attention (block_size %d)" % c.raw.get("attn_res_block_size", 0), K + " vz_k_attn_res"),
           ("QMV q/k/v/g, f_a, f_b, b projections", A), ("short causal depthwise conv k=4 + SiLU (rolling state)", K + " vz_k_conv"),
           ("KDA gate: g = lower_bound * sigmoid(exp(A_log) * (f_b(f_a x) + dt_bias))  (gate_lower_bound -5)", K + " vz_k_gate"),
           ("beta = sigmoid(b_proj x)", A + " (MAP sigmoid)"), ("q/k L2 norm per head (eps 1e-6), q * hd^-0.5", K + " vz_k_l2norm"),
           ("LATT mode 1 (gated delta rule, per-channel decay)", A),
           ("o_norm: RMSNorm per head * sigmoid(g_proj x)", K + " vz_k_rmsnorm_gated"), ("QMV o_proj", A)]
    mla = [("AttnRes before attention", K + " vz_k_attn_res"), ("NORM rms", A), ("QMV q_a, NORM q_a_norm, QMV q_b", A),
           ("QMV kv_a_proj_with_mqa -> c_kv (512) | k_rope (64)", A), ("NORM kv_a_norm", A),
           ("no RoPE in MLA (mla_use_nope = true)", A),
           ("split kv_b_proj into W_UK / W_UV (import time)", A + " (importer step)"),
           ("DSA indexer: QMV wq_b / wk / weights_proj; LayerNorm (weight + bias) on the index key", K + " vz_k_layernorm"),
           ("indexer scores sum_h w_h * dI^-0.5 * HI^-0.5 * relu(qI_h . kI), top-2048", A + " (vz_dsa_select)"),
           ("sparse MLA over the LATENT cache (selected positions)", K + " vz_mla_sparse"),
           ("output gate sigmoid(g_proj x)", A + " (MAP sigmoid / mul)"), ("QMV o_proj", A)]
    moe = [("AttnRes before the FFN", K + " vz_k_attn_res"), ("NORM rms (post_attention_layernorm)", A),
           ("QMV router (F32) + SROUTE sigmoid + bias, top-16, renorm, scale", A),
           ("QMV routed_expert_down_proj 7168 -> 3584", A), ("DSP over 896 experts, MXFP4 QMV (w1, w3, w2) in 3584 space", A),
           ("SiTU-GLU: 4 tanh(g/4) sigmoid(g) * 25 tanh(u/25) inside the experts", K + " vz_k_situ_mul"),
           ("NORM routed_expert_norm (latent_moe_use_norm), QMV routed_expert_up_proj 3584 -> 7168", A),
           ("shared experts: gate/up/down (2 x 3072) with SiTU-GLU + MAP add", A + " + " + K)]
    final = [("final AttnRes over all blocks (output_attn_res_norm / proj, no output norm)", K + " vz_k_attn_res"),
             ("NORM, lm_head", A)]
    return dict(kda_layer=kda, mla_dsa_layer=mla, moe_ffn=moe, dense_ffn_layer0=[("QMV gate/up/down 33792", A),
                ("SiTU-GLU", K + " vz_k_situ_mul")], final=final)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--index", help="gzip'd newline list of tensor names, or model.safetensors.index.json")
    ap.add_argument("--headers", help="directory of safetensors header JSON files (range-read)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    c = KimiConfig(json.load(open(a.config)))
    plan = tensor_plan(c)
    rep = dict(label="metadata-level adapter report: the model was NOT converted or run",
               layers=dict(total=c.L, kda=len(c.kda), mla=len(c.full_attn), dsa=len(c.dsa), dense_ffn=c.first_dense,
                           moe=c.L - c.first_dense, mla_layers_0based=c.full_attn),
               experts=dict(routed=c.E, per_token=c.topk, shared=c.n_shared, router=c.router, renormalise=c.renorm,
                            latent_width=c.latent, expert_ff=c.exp_ff),
               plan_entries=len(plan), memory=memory(c), program_plan=program_plan(c))
    if a.index:
        if a.index.endswith(".gz"):
            names = gzip.open(a.index, "rt").read().split("\n")
        else:
            names = list(json.load(open(a.index))["weight_map"])
        rep["index_check"] = check_index(plan, names)
    if a.headers:
        rep["header_checks"] = {f: check_header(plan, json.load(open(os.path.join(a.headers, f))))
                                for f in sorted(os.listdir(a.headers)) if f.endswith(".json")}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps({k: rep[k] for k in ("layers", "experts", "plan_entries")}, indent=1))
    if "index_check" in rep:
        print("index:", {k: v for k, v in rep["index_check"].items() if k.startswith("n_") or k in ("planned", "in_index")})
    for f, r in rep.get("header_checks", {}).items():
        print("header", f, r["checked"], "checked,", r["n_mismatches"], "mismatches", r["mismatches"][:3])


if __name__ == "__main__":
    main()
