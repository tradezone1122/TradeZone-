#!/usr/bin/env python3
"""VOID ZERO — OLMoE validation against an independent PyTorch reference, layer by layer.

The full float32 OLMoE-1B-7B needs ~28 GB, more than this machine's RAM, so the reference cannot load
the whole model. Instead it runs the ORIGINAL Hugging Face modules (transformers OlmoeDecoderLayer,
OlmoeRotaryEmbedding, eager attention) one layer at a time: each layer's weights are read from the
original safetensors (bf16 -> float32), the layer is applied to the full sequence, then freed.
Embedding, final norm and LM head are plain float32 tensor ops. This is a complete, independent
float32 forward pass of the same model, chained exactly like the real one.

    python3 tools/vz_validate_moe.py --hf <olmoe_dir> --vzm a.vzm [b.vzm] --out results/phase7/validation_olmoe.json

VZM files are run in stream mode (the f32 file does not fit in RAM). Compared per layer:
attn_norm, attn_out, router logits, selected experts (top-k set agreement), mlp_out, layer_out,
then final_norm and logits (+ top-1 / top-10 agreement and greedy generation agreement).
"""
import argparse
import gc
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402
from vz_validate import logit_metrics, metrics  # noqa: E402

PROMPTS = ["The capital of France is", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
           "In 1969, the first humans to walk on the Moon were"]


class LayerwiseReference:
    def __init__(self, hf, threads=4):
        import torch
        from safetensors import safe_open
        from transformers import AutoConfig
        from transformers.models.olmoe import modeling_olmoe as mo
        torch.set_num_threads(threads)
        self.torch, self.mo = torch, mo
        self.cfg = AutoConfig.from_pretrained(hf)
        self.cfg._attn_implementation = "eager"
        wm = json.load(open(os.path.join(hf, "model.safetensors.index.json")))["weight_map"]
        self.handles = {f: safe_open(os.path.join(hf, f), framework="pt") for f in set(wm.values())}
        self.wm = wm
        self.rope = mo.OlmoeRotaryEmbedding(self.cfg)

    def w(self, name):
        return self.handles[self.wm[name]].get_tensor(name).float()

    def layer(self, i):
        torch = self.torch
        lay = self.mo.OlmoeDecoderLayer(self.cfg, i).float().eval()
        p = f"model.layers.{i}."
        sd = {"input_layernorm.weight": self.w(p + "input_layernorm.weight"),
              "post_attention_layernorm.weight": self.w(p + "post_attention_layernorm.weight"),
              "mlp.gate.weight": self.w(p + "mlp.gate.weight")}
        for n in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
            sd[f"self_attn.{n}.weight"] = self.w(p + f"self_attn.{n}.weight")
        E = self.cfg.num_experts
        sd["mlp.experts.gate_up_proj"] = torch.stack(
            [torch.cat([self.w(p + f"mlp.experts.{e}.gate_proj.weight"), self.w(p + f"mlp.experts.{e}.up_proj.weight")], 0)
             for e in range(E)])
        sd["mlp.experts.down_proj"] = torch.stack([self.w(p + f"mlp.experts.{e}.down_proj.weight") for e in range(E)])
        missing, unexpected = lay.load_state_dict(sd, strict=True), None
        return lay

    def run(self, ids):
        torch = self.torch
        cap = {}
        T = len(ids)
        x = self.w("model.embed_tokens.weight")[torch.tensor(ids)][None]
        cap[("embed", -1)] = x[0].numpy().copy()
        pos = torch.arange(T)[None]
        cos_sin = self.rope(x, pos)
        mask = torch.full((T, T), torch.finfo(torch.float32).min).triu(1)[None, None]
        for i in range(self.cfg.num_hidden_layers):
            lay = self.layer(i)
            hooks = [lay.input_layernorm.register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(("attn_norm", i), o[0].detach().numpy().copy())),
                     lay.self_attn.o_proj.register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(("attn_out", i), o[0].detach().numpy().copy())),
                     lay.mlp.gate.register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(("router", i), o[0].detach().numpy().copy())),
                     lay.mlp.register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(("mlp_out", i), o[0].detach().numpy().copy()))]
            with torch.no_grad():
                out = lay(x, attention_mask=mask, position_ids=pos, position_embeddings=cos_sin)
            x = out[0] if isinstance(out, tuple) else out
            cap[("layer_out", i)] = x[0].numpy().copy()
            for h in hooks:
                h.remove()
            del lay
            gc.collect()
        with torch.no_grad():
            nw = self.w("model.norm.weight")
            var = x.pow(2).mean(-1, keepdim=True)
            xn = x * torch.rsqrt(var + self.cfg.rms_norm_eps) * nw
            cap[("final_norm", -1)] = xn[0].numpy().copy()
            logits = xn[0] @ self.w("lm_head.weight").T
        return logits.numpy(), cap


def topk_agreement(r_vz, r_ref, k):
    a = np.argsort(-r_vz, -1)[:, :k]
    b = np.argsort(-r_ref, -1)[:, :k]
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(a, b)]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--vzm", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen", type=int, default=24)
    a = ap.parse_args()
    tok = vz_lib.load_tokenizer(a.hf)
    prompts = [(p, tok.encode(p).ids) for p in PROMPTS]

    # 1) VOID ZERO outputs first (stream mode), then free it before the reference runs
    vz = {}
    for path in a.vzm:
        name = os.path.basename(path)
        m = vz_lib.Model(path, mode=vz_lib.MODE_STREAM, max_seq=256, io_threads=4, ring=3)
        out = []
        for p, ids in prompts:
            cap = {}
            m.capture(cap)
            lg = m.forward(ids, 0, all_logits=True)
            m.capture(None)
            logits, pos, gen = m.forward(ids, 0), len(ids), []
            for _ in range(a.gen):
                t = int(np.argmax(logits))
                gen.append(t)
                logits = m.forward([t], pos)
                pos += 1
            out.append((lg, cap, gen))
        vz[name] = out
        m.close()
        print(f"[vz] {name} done")

    # 2) layer-wise PyTorch reference
    t0 = time.time()
    ref = LayerwiseReference(a.hf)
    ref_out = []
    first = next(iter(vz.values()))
    for (p, ids), (_, _, vgen) in zip(prompts, first):
        lg, cap = ref.run(ids)
        # greedy agreement by teacher forcing: one reference pass over prompt + VOID ZERO's greedy tokens.
        # ref_next[i] is the reference's greedy choice after prompt + vgen[:i]; the identical-prefix
        # length is the first i where ref_next[i] != vgen[i]  (same result as generating separately).
        full, _ = ref.run(list(ids) + vgen[:-1])
        ref_next = [int(np.argmax(full[len(ids) - 1 + i])) for i in range(len(vgen))]
        ref_out.append((lg, cap, ref_next))
        print(f"[ref] {p[:30]!r} done ({time.time() - t0:.0f}s)")

    K = ref.cfg.num_experts_per_tok
    report = {"reference": "transformers OlmoeDecoderLayer (fp32, eager), layer-by-layer from original safetensors",
              "prompts": PROMPTS, "files": {}}
    for name, outs in vz.items():
        rep, worst = {"prompts": []}, {}
        for (p, ids), (vl, vcap, vgen), (rl, rcap, rgen) in zip(prompts, outs, ref_out):
            T = len(ids)
            layers = {}
            for key, rv in rcap.items():
                mt = metrics(vcap[key].reshape(T, -1), rv.reshape(T, -1))
                if key[0] == "router":
                    mt["topk_set_agreement"] = topk_agreement(vcap[key].reshape(T, -1), rv.reshape(T, -1), K)
                layers[f"{key[0]}[{key[1]}]"] = mt
                if key[0] not in worst or mt["rel"] > worst[key[0]]["rel"]:
                    worst[key[0]] = dict(mt, where=f"{p[:20]!r} l={key[1]}")
            lm = dict(metrics(vl, rl), **logit_metrics(vl, rl))
            same = next((i for i, (x, y) in enumerate(zip(vgen, rgen)) if x != y), len(vgen))
            if name != next(iter(vz)):
                same = None   # teacher forcing used the first file's tokens; not comparable for others
            rep["prompts"].append(dict(prompt=p, logits=lm, layers=layers, gen_ref_next=tok.decode(rgen),
                                       gen_vz=tok.decode(vgen), gen_identical_prefix_tokens=same, gen_len=a.gen))
            if "logits" not in worst or lm["rel"] > worst["logits"]["rel"]:
                worst["logits"] = lm
        rep["worst_by_kind"] = worst
        rtk = [v["topk_set_agreement"] for pr in rep["prompts"] for k, v in pr["layers"].items() if k.startswith("router")]
        rep["router_topk_set_agreement_min"] = float(min(rtk))
        rep["router_topk_set_agreement_mean"] = float(np.mean(rtk))
        report["files"][name] = rep
        print(f"\n=== {name} ===")
        print(f"{'kind':<11} {'max_abs':>10} {'mean_abs':>10} {'rel':>10} {'cos_min':>9}")
        for k in ("embed", "attn_norm", "attn_out", "router", "mlp_out", "layer_out", "final_norm", "logits"):
            w = worst[k]
            print(f"{k:<11} {w['max_abs']:>10.3e} {w['mean_abs']:>10.3e} {w['rel']:>10.3e} {w['cos_min']:>9.6f}  {w.get('where', '')}")
        print(f"router top-{K} expert-set agreement: min {rep['router_topk_set_agreement_min']:.3f} mean {rep['router_topk_set_agreement_mean']:.4f}")
        for pr in rep["prompts"]:
            lg = pr["logits"]
            print(f"  {pr['prompt'][:28]!r:<32} top1={lg['top1_agree']:.3f} top10_overlap={lg['top10_overlap']:.3f} "
                  f"greedy_identical={pr['gen_identical_prefix_tokens']}/{a.gen}  vz={pr['gen_vz'][:40]!r}")
    print("note: greedy agreement is measured for the FIRST --vzm file (teacher forcing on its tokens)")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"\n[validate] wrote {a.out}")


if __name__ == "__main__":
    main()
