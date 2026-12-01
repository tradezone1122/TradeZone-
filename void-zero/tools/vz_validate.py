#!/usr/bin/env python3
"""VOID ZERO — correctness validation against an independent PyTorch reference.

Reference: Hugging Face `transformers` Qwen2ForCausalLM running in PyTorch, float32, eager attention,
loaded from the ORIGINAL safetensors (not from VZM). It is used only as a judge; VOID ZERO computes
its outputs entirely in libvoidzero.so.

    python3 tools/vz_validate.py --hf <hf_dir> --vzm a.vzm [b.vzm ...] --out results/phase6b/validation.json

For each VZM file and each prompt it compares, position by position:
    embed, attn_norm[l], attn_out[l], mlp_out[l], layer_out[l] (l = 0..L-1), final_norm, logits
with: max abs error, mean abs error, relative error ||a-b||/||b||, cosine similarity (min over tokens),
top-1 agreement and top-10 overlap/order of the logits, and greedy generation agreement.
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vz_lib  # noqa: E402

PROMPTS = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "Water boils at a temperature of",
    "In 1969, the first humans to walk on the Moon were",
    "مرحبا، اسمي",
]


def metrics(a, b):
    a = a.astype(np.float64).reshape(b.shape)
    b = b.astype(np.float64)
    d = a - b
    flat_a, flat_b = a.reshape(a.shape[0], -1), b.reshape(b.shape[0], -1)
    cos = (flat_a * flat_b).sum(1) / (np.linalg.norm(flat_a, axis=1) * np.linalg.norm(flat_b, axis=1) + 1e-300)
    return dict(max_abs=float(np.abs(d).max()), mean_abs=float(np.abs(d).mean()),
                rel=float(np.linalg.norm(d) / (np.linalg.norm(b) + 1e-300)), cos_min=float(cos.min()))


def logit_metrics(a, b, k=10):
    top1 = float((a.argmax(-1) == b.argmax(-1)).mean())
    ta, tb = np.argsort(-a, -1)[:, :k], np.argsort(-b, -1)[:, :k]
    overlap = float(np.mean([len(set(x) & set(y)) / k for x, y in zip(ta, tb)]))
    same_order = float(np.mean([np.array_equal(x, y) for x, y in zip(ta, tb)]))
    return dict(top1_agree=top1, top10_overlap=overlap, top10_same_order=same_order)


class Reference:
    def __init__(self, hf_dir, threads):
        import torch
        from transformers import AutoModelForCausalLM
        torch.set_num_threads(threads)
        self.torch = torch
        self.model = AutoModelForCausalLM.from_pretrained(hf_dir, dtype=torch.float32,
                                                          attn_implementation="eager").eval()
        self.cap = {}
        mm = self.model.model

        def hook(name, layer):
            def f(_m, _i, out):
                t = out[0] if isinstance(out, (tuple, list)) else out
                self.cap[(name, layer)] = t.detach().float().numpy().reshape(-1).copy()
            return f
        mm.embed_tokens.register_forward_hook(hook("embed", -1))
        mm.norm.register_forward_hook(hook("final_norm", -1))
        for l, lay in enumerate(mm.layers):
            lay.input_layernorm.register_forward_hook(hook("attn_norm", l))
            lay.self_attn.o_proj.register_forward_hook(hook("attn_out", l))
            lay.mlp.register_forward_hook(hook("mlp_out", l))
            lay.register_forward_hook(hook("layer_out", l))

    def run(self, ids):
        self.cap = {}
        with self.torch.no_grad():
            out = self.model(self.torch.tensor([ids]), use_cache=False)
        return out.logits[0].float().numpy(), dict(self.cap)

    def greedy(self, ids, n):
        with self.torch.no_grad():
            out = self.model.generate(self.torch.tensor([ids]), max_new_tokens=n, do_sample=False,
                                      pad_token_id=self.model.config.eos_token_id)
        return out[0, len(ids):].tolist()


def vz_greedy(model, ids, n):
    logits = model.forward(ids, 0)
    out, pos = [], len(ids)
    for _ in range(n):
        t = int(np.argmax(logits))
        out.append(t)
        logits = model.forward([t], pos)
        pos += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hf", required=True)
    ap.add_argument("--vzm", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--gen", type=int, default=32)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()

    tok = vz_lib.load_tokenizer(a.hf)
    t0 = time.time()
    ref = Reference(a.hf, a.threads)
    print(f"[ref] transformers reference loaded ({time.time() - t0:.1f}s)")
    prompts = [(p, tok.encode(p).ids) for p in PROMPTS]
    ref_out = []
    for p, ids in prompts:
        logits, cap = ref.run(ids)
        gen = ref.greedy(ids, a.gen)
        ref_out.append((logits, cap, gen))
    print(f"[ref] reference outputs computed ({time.time() - t0:.1f}s)")

    report = {"reference": "transformers %s / torch %s, float32, eager attention" % (
        __import__("transformers").__version__, ref.torch.__version__), "prompts": PROMPTS, "files": {}}
    for path in a.vzm:
        name = os.path.basename(path)
        m = vz_lib.Model(path, max_seq=512)
        file_rep = {"weight_type": int(m.h.wtype), "prompts": []}
        worst = {}
        for (p, ids), (rl, rcap, rgen) in zip(prompts, ref_out):
            cap = {}
            m.capture(cap)
            vl = m.forward(ids, 0, all_logits=True)
            m.capture(None)
            layers = {}
            for key, rv in rcap.items():
                if key not in cap:
                    raise SystemExit(f"missing VZ capture {key}")
                T = len(ids)
                mt = metrics(cap[key].reshape(T, -1), rv.reshape(T, -1))
                layers[f"{key[0]}[{key[1]}]" if key[1] >= 0 else key[0]] = mt
                kind = key[0]
                if kind not in worst or mt["rel"] > worst[kind]["rel"]:
                    worst[kind] = dict(mt, where=f"{p[:20]!r} l={key[1]}")
            lm = dict(metrics(vl, rl), **logit_metrics(vl, rl))
            vgen = vz_greedy(m, ids, a.gen)
            agree = next((i for i, (x, y) in enumerate(zip(vgen, rgen)) if x != y), min(len(vgen), len(rgen)))
            file_rep["prompts"].append(dict(prompt=p, n_tokens=len(ids), logits=lm, layers=layers,
                                            gen_ref=tok.decode(rgen), gen_vz=tok.decode(vgen),
                                            gen_identical_prefix_tokens=agree, gen_len=a.gen))
            worst["logits"] = lm if "logits" not in worst or lm["rel"] > worst["logits"]["rel"] else worst["logits"]
        file_rep["worst_by_kind"] = worst
        report["files"][name] = file_rep
        m.close()
        print(f"\n=== {name} ===")
        print(f"{'kind':<11} {'max_abs':>10} {'mean_abs':>10} {'rel':>10} {'cos_min':>9}   worst at")
        for k in ("embed", "attn_norm", "attn_out", "mlp_out", "layer_out", "final_norm", "logits"):
            w = worst[k]
            print(f"{k:<11} {w['max_abs']:>10.3e} {w['mean_abs']:>10.3e} {w['rel']:>10.3e} {w['cos_min']:>9.6f}   {w.get('where', '')}")
        for pr in file_rep["prompts"]:
            lg = pr["logits"]
            print(f"  {pr['prompt'][:28]!r:<32} top1={lg['top1_agree']:.3f} top10_overlap={lg['top10_overlap']:.3f} "
                  f"top10_order={lg['top10_same_order']:.3f} greedy_identical={pr['gen_identical_prefix_tokens']}/{a.gen}")
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(report, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(f"\n[validate] wrote {a.out}")


if __name__ == "__main__":
    main()
