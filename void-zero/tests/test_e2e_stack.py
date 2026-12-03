#!/usr/bin/env python3
"""End-to-end AI-stack tests on REAL checkpoints (CPU execution; not VOID hardware):

  text -> HF tokenizer (tokenizer.json) -> VOID LANG program (lang/*.void) -> voidc -> VZX -> VOID runtime (vz_lib)
       -> greedy generation -> detokenised text,  plus serving over the S6 multi-process cluster + HTTP frontend.

References (independent of the VOID runtime):
  * Qwen2.5-0.5B (Q4 mixed VZM): PyTorch / transformers FP32 model from the original safetensors, teacher-forced on
    prompt + VOID's continuation: top-1 agreement of PyTorch's next-token choice with VOID's greedy choice.
  * OLMoE-1B-7B (Q4 activation-aware VZM): the full HF model does not fit in 15 GB RAM as FP32, so the reference is the
    Q8G64 VZM (validated against PyTorch in phase 6B/10: <= 2.4e-6 at F32, same experts) run by the legacy engine
    (vz_llm forward, not the VZX runtime), teacher-forced the same way.
Acceptance (fixed BEFORE the first run, not tuned): top-1 agreement >= 0.80 over the generated positions; generated
text non-empty and re-tokenises to a prefix-consistent sequence; 2-process cluster + HTTP tokens == single process.
Results: results/e2e/e2e_stack.json.

    python3 tests/test_e2e_stack.py
"""
import json
import os
import sys
import tempfile
import threading
import unittest
import urllib.request

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_lib  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

M = "/home/user/models/"
QWEN_HF, QWEN_VZM = M + "Qwen2.5-0.5B", M + "vzm/qwen2.5-0.5b-q4mix.vzm"
OLMOE_HF, OLMOE_VZM, OLMOE_REF = M + "OLMoE-1B-7B", M + "vzm/olmoe-1b-7b-q4aw.vzm", M + "vzm/olmoe-1b-7b-q8.vzm"
OUT = os.path.join(ROOT, "results", "e2e", "e2e_stack.json")
PROMPTS = ["The capital of France is", "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
           "Photosynthesis is the process by which"]
N_NEW = 24
MIN_AGREE = 0.80
REC = {"label": "CPU execution of the VOID runtime on real checkpoints; not VOID hardware", "min_top1_agreement": MIN_AGREE}


def tokenizer(hf):
    from tokenizers import Tokenizer
    return Tokenizer.from_file(os.path.join(hf, "tokenizer.json"))


def void_generate(lang, vzm, ids, n_new, entry=None):
    tmp = tempfile.mkdtemp(prefix="e2e_")
    vzx = os.path.join(tmp, "p.vzx")
    kw = dict(model_override=vzm, **(dict(entry=entry) if entry else {}))
    compile_source(open(os.path.join(ROOT, "lang", lang + ".void")).read(), vzx, **kw)
    m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=len(ids) + n_new + 8)
    rt = vz_lib.Runtime(vzx, m, max_t=128, max_seq=len(ids) + n_new + 8)
    try:
        out, lg = [], rt.run(ids, pos=0)[0]
        for i in range(n_new):
            t = int(np.argmax(lg))
            out.append(t)
            lg = rt.run([t], pos=len(ids) + i)[0]
        return out, vzx
    finally:
        rt.close()
        m.close()


def agreement(ref_next, ids, gen):
    """ref_next(seq) -> argmax next-token ids for every position of seq; compare at the generated positions"""
    seq = ids + gen
    nxt = ref_next(seq)
    pred = nxt[len(ids) - 1:len(seq) - 1]
    return float(np.mean(np.array(pred) == np.array(gen))), int(next((i for i, (a, b) in enumerate(zip(pred, gen)) if a != b), len(gen)))


@unittest.skipUnless(os.path.exists(QWEN_VZM) and os.path.exists(QWEN_HF), "BLOCKED: Qwen2.5-0.5B files not present")
class TestE2EQwen(unittest.TestCase):
    def test_qwen_full_stack_vs_pytorch(self):
        import torch
        from transformers import AutoModelForCausalLM
        tok = tokenizer(QWEN_HF)
        hf = AutoModelForCausalLM.from_pretrained(QWEN_HF, torch_dtype=torch.float32).eval()

        def ref_next(seq):
            with torch.no_grad():
                return hf(torch.tensor([seq])).logits[0].argmax(-1).tolist()
        res = []
        for p in PROMPTS:
            ids = tok.encode(p).ids
            gen, _ = void_generate("qwen2", QWEN_VZM, ids, N_NEW)
            text = tok.decode(gen)
            ag, first_diff = agreement(ref_next, ids, gen)
            with torch.no_grad():
                hf_greedy = hf.generate(torch.tensor([ids]), max_new_tokens=N_NEW, do_sample=False)[0, len(ids):].tolist()
            res.append(dict(prompt=p, void_text=text, top1_agreement=ag, first_disagreement=first_diff,
                            pytorch_greedy_text=tok.decode(hf_greedy),
                            identical_greedy_prefix=int(next((i for i, (a, b) in enumerate(zip(gen, hf_greedy)) if a != b), N_NEW))))
            self.assertTrue(text.strip(), p)
            self.assertEqual(tok.decode(tok.encode(p + text).ids), p + text)      # detokenise / re-tokenise round trip
        REC["qwen2.5-0.5b_q4mix_vs_pytorch_fp32"] = res
        mean = float(np.mean([r["top1_agreement"] for r in res]))
        REC["qwen_mean_agreement"] = mean
        self.assertGreaterEqual(mean, MIN_AGREE, res)

    def test_qwen_served_by_cluster_http(self):
        import vz_cluster as VC
        tok = tokenizer(QWEN_HF)
        ids = tok.encode(PROMPTS[0]).ids
        ref, _ = void_generate("qwen2", QWEN_VZM, ids, 12)
        c = VC.Cluster(QWEN_VZM, os.path.join(ROOT, "lang", "qwen2.void"), 2, max_t=32, max_seq=64, root="/home/user",
                       thread_env={"OMP_NUM_THREADS": "2"})
        srv = VC.serve_http(c, 0)
        th = threading.Thread(target=srv.serve_forever, daemon=True)
        th.start()
        try:
            req = urllib.request.Request(f"http://127.0.0.1:{srv.server_address[1]}/generate",
                                         data=json.dumps(dict(tokens=ids, n_new=12)).encode(),
                                         headers={"Content-Type": "application/json"})
            r = json.loads(urllib.request.urlopen(req, timeout=300).read())
        finally:
            srv.shutdown()
            c.close()
        REC["qwen_cluster_http"] = dict(devices=2, tokens_equal_single_process=r["tokens"] == ref, text=tok.decode(r["tokens"]))
        self.assertEqual(r["tokens"], ref)


@unittest.skipUnless(all(os.path.exists(p) for p in (OLMOE_VZM, OLMOE_REF, OLMOE_HF)), "BLOCKED: OLMoE files not present")
class TestE2EOlmoe(unittest.TestCase):
    def test_olmoe_full_stack_vs_q8_engine(self):
        tok = tokenizer(OLMOE_HF)
        runs = []
        for p in PROMPTS:
            ids = tok.encode(p).ids
            gen, _ = void_generate("olmoe", OLMOE_VZM, ids, N_NEW, entry="olmoe")
            runs.append((p, ids, gen))
        ref = vz_lib.Model(OLMOE_REF, mode=vz_lib.MODE_RAM, max_seq=128)          # loaded after the Q4 model is closed
        try:
            res = []
            for p, ids, gen in runs:
                ag, first_diff = agreement(lambda s: ref.forward(s, 0, all_logits=True).argmax(-1).tolist(), ids, gen)
                text = tok.decode(gen)
                res.append(dict(prompt=p, void_text=text, top1_agreement=ag, first_disagreement=first_diff))
                self.assertTrue(text.strip(), p)
        finally:
            ref.close()
        REC["olmoe_q4aw_vs_q8_engine"] = res
        mean = float(np.mean([r["top1_agreement"] for r in res]))
        REC["olmoe_mean_agreement"] = mean
        self.assertGreaterEqual(mean, MIN_AGREE, res)


def tearDownModule():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    old = {}
    if os.path.exists(OUT):
        with open(OUT) as fh:
            old = json.load(fh)
    old.update(REC)
    with open(OUT, "w") as fh:
        json.dump(old, fh, indent=1, ensure_ascii=False)


if __name__ == "__main__":
    unittest.main(verbosity=2)
