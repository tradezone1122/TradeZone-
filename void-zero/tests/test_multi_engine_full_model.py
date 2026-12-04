#!/usr/bin/env python3
"""R2: a WHOLE model on the multi-engine top — Qwen2.5-0.5B (24 decoder layers, embedding, GQA attention with KV
cache, SwiGLU, final norm, tied LM head over 151,936 tokens), compiled from VOID LANG and run tensor-parallel on
rtl/vz_multi_engine2.sv (2 x 2 VC mesh, 3 x engine2, DDW 64 engines), HDL simulation (Verilator).

    lang/qwen2.void (unmodified) -> voidc -> VZX -> tools/vz_vzx2h2.py -> VZX-H v2 (the single-engine program, unchanged)
      -> tools/vz_tp.py (R2 protocol: COPYM multicast broadcast, two-word data flits, WR2 host writes, resident
         programs, descriptor diffs) -> host script -> 3 engines
      -> every position: the 151,936 logits streamed engine 0 -> host over the mesh (COPY to node 0)

Positions: the first 2 prompt tokens, then 1 greedy token. The host script is prepared before the simulation, so the
generated token is taken from the single-engine device model's argmax; the test then requires the multi-engine logits'
argmax to be that same token (and the C runtime's).
Acceptance:
  * logits at every position == the single-engine device model (tools/vz_a5.py seq2_exec) bit for bit;
  * engine 0's ENTIRE data memory after the last position (2**19 words: KV cache of 24 layers, every intermediate)
    == the device model, bit for bit;
  * every token == the C runtime's token (MEASURED-CPU) at that position;
  * every DONE status 0, no refusal, nothing dropped, no timeout.
Results: results/full_model/qwen2_5_0_5b_multi_engine.json. Labels: HDL-SIM (cycles of this configuration and
testbench memory models, latency 0; no frequency; not hardware). Model files absent -> SKIPPED as BLOCKED.
"""
import json
import os
import shutil
import sys
import tempfile
import time
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_a5 as A  # noqa: E402
import vz_multi as MU  # noqa: E402
import vz_tp as TP  # noqa: E402

VZM = "/home/user/models/vzm/qwen2.5-0.5b-q4.vzm"
TOK = "/home/user/models/data/qwen_eval.npy"
AW, IAW, QACT_AW, L, DMAX, DDW = 19, 11, 7, 16, 2048, 64
PROMPT, GEN = 2, 1
HAVE = os.path.exists(VZM) and os.path.exists(TOK) and shutil.which("verilator") is not None


@unittest.skipUnless(HAVE, "BLOCKED: Qwen2.5-0.5B model / token files or verilator not present")
class TestMultiEngineFullModel(unittest.TestCase):
    def test_qwen2_5_0_5b_three_engines(self):
        import vz_lib
        import vz_vzx2h2 as X2
        from voidc.voidc import compile_source
        tmp = tempfile.mkdtemp(prefix="mefm_")
        self.addCleanup(shutil.rmtree, tmp, True)
        src = open(os.path.join(ROOT, "lang", "qwen2.void")).read()
        prompt = np.load(TOK)[:PROMPT].astype(np.int32)
        vzx_path = os.path.join(tmp, "qwen2.vzx")
        compile_source(src, vzx_path, entry="qwen2", model_override=VZM)
        emb_cache = {}

        def emb_rows(name):
            if name not in emb_cache:
                emb_cache[name] = X2.c_runtime_embedding(VZM, name)
            return emb_cache[name]
        ext_path = os.path.join(tmp, "ext.bin")
        tr = X2.Translator(vzx_path, VZM, ext_path, AW=AW, max_pos=8, IAW=IAW, QACT_AW=QACT_AW, emb_rows=emb_rows,
                           ext_align=4096)
        mem0 = tr.finalize()
        extb = A.read_bytes(tr.ext_path)
        tin, yout = tr.reg[tr.p["in_reg"]], tr.reg[tr.p["out_reg"]]
        V = tr.p["regs"][tr.p["out_reg"]]["cols"]
        m = vz_lib.Model(VZM)
        rt = vz_lib.Runtime(vzx_path, m, max_t=4, max_seq=64)

        tp = TP.TPHost(NE=3, multicast=True, two=True, resident=True, diff=True, IM=1 << IAW)
        ref = mem0.copy()
        nload = tp.write_nonzero(0, mem0)
        tokens, ref_logits, c_tokens, prog_len, t_model = [], [], [], [], 0.0
        tok = int(prompt[0])
        for t in range(PROMPT + GEN):
            if t < PROMPT:
                tok = int(prompt[t])
            tokens.append(tok)
            prog, dsc = tr.program(t)
            data = tr.position_data(t)
            data[tin] = [tok]
            for a, w in list(dsc.items()) + list(data.items()):
                ref[a:a + len(w)] = w
                tp.write(0, a, w)
            before = ref.copy()
            tp.run_program(prog, before)
            t0 = time.time()
            ms = A.seq2_exec(ref, prog, extb, L=L, DMAX=DMAX, QACT_AW=QACT_AW)
            t_model += time.time() - t0
            self.assertEqual(ms["err"], "done")
            prog_len.append(len(prog))
            lg = ref[yout:yout + V].copy()
            ref_logits.append(lg)
            c_log = rt.run(tokens=np.array([tok], np.int32), T=1, pos=t)[0]
            c_tokens.append(int(np.argmax(c_log)))
            # logits -> host over the mesh (engine 0 -> node 0), tagged by position
            tp.h.send(0, MU.COPY, addr=yout, d0=yout, d1=V, tag=20 + t)
            tp.n[MU.CDONE] += 1
            tp.h.wait(MU.CDONE, tp.n[MU.CDONE])
            tok = int(np.argmax(lg.view(np.float32)))                  # next token (greedy), from the device model
        N = 1 << AW
        tp.h.send(0, MU.COPY, addr=0, d0=0, d1=N, tag=1)                 # engine 0's whole memory -> host
        tp.n[MU.CDONE] += 1
        tp.h.wait(MU.CDONE, tp.n[MU.CDONE])

        exe = MU.compile_multi(AW=AW, L=L, DMAX=DMAX, IAW=IAW, QACT_AW=QACT_AW, DDW=DDW)
        t0 = time.time()
        rx, _, res, eng, so = MU.run_multi(exe, tp.h, tr.ext_path, maxcyc=2000000000)
        sim_s = time.time() - t0
        self.assertEqual(res["timeout"], 0, so[-2000:])
        self.assertEqual(res["dropped"], 0)
        dones = [f for _, f in rx if f["cmd"] == MU.DONE]
        self.assertEqual(len(dones), tp.n[MU.DONE])
        self.assertTrue(all(f["d0"] == 0 for f in dones), [f for f in dones if f["d0"]][:3])
        cds = [(c, f) for c, f in rx if f["cmd"] == MU.CDONE]
        self.assertEqual(len(cds), tp.n[MU.CDONE])
        self.assertTrue(all(f["d0"] == 0 for _, f in cds))
        self.assertTrue(all(e["refused"] == 0 for e in eng))
        got = {}
        for c, f in rx:
            if f["cmd"] in (MU.WRD, MU.WRD2):
                g = got.setdefault(f["tag"], {})
                g[f["addr"]] = f["d1"]
                if f["cmd"] == MU.WRD2:
                    g[f["addr"] + 1] = f["d0"]
        rows = []
        for t in range(PROMPT + GEN):
            g = got[20 + t]
            lg = np.array([g[yout + i] for i in range(V)], np.uint32)
            self.assertTrue(np.array_equal(lg, ref_logits[t]), f"position {t}: logits != single-engine model")
            et = int(np.argmax(lg.view(np.float32)))
            self.assertEqual(et, c_tokens[t], f"position {t}: token {et} != C runtime {c_tokens[t]}")
            if t + 1 < PROMPT + GEN and t + 1 >= PROMPT:
                self.assertEqual(et, tokens[t + 1])
            rows.append(dict(pos=t, input_token=tokens[t], next_token_engine=et, next_token_c_runtime=c_tokens[t],
                             logits_bit_exact_vs_single_engine_model=True, engine_instructions_single=prog_len[t]))
        g = got[1]
        full = np.array([g[a] for a in range(N)], np.uint32)
        self.assertTrue(np.array_equal(full, ref), "engine 0 memory != single-engine model memory")
        # per-position span on the mesh: between consecutive logits COPYDONEs (position 0 includes the load)
        cd_cyc = [c for c, f in cds if 20 <= f["tag"] < 20 + PROMPT + GEN]
        span = [cd_cyc[t] - cd_cyc[t - 1] for t in range(1, len(cd_cyc))]
        # logits readback of a position = its COPYDONE cycle - the last DONE before it (the position's last engine run)
        done_cyc = sorted(c for c, f in rx if f["cmd"] == MU.DONE)
        readback = [c - max(d for d in done_cyc if d < c) for c in cd_cyc]
        compute = [span[t - 1] - readback[t] for t in range(1, len(cd_cyc))]
        single = None
        p = os.path.join(ROOT, "results", "full_model", "qwen2_5_0_5b_engine.json")
        if os.path.exists(p):
            single = [r.get("cycles") for r in json.load(open(p)).get("positions", [])]
        out = dict(label="HDL-SIM (Verilator): VOID LANG -> voidc -> VZX -> vz_vzx2h2 -> VZX-H v2 -> vz_tp (R2 protocol) "
                         "-> rtl/vz_multi_engine2.sv (2 x 2 VC mesh, 3 x engine2, DDW 64); testbench AXI memory "
                         "models (latency 0); cycles only, no frequency, not hardware",
                   model=os.path.basename(VZM), engines=3, positions=rows, tokens=tokens,
                   whole_memory_bit_exact=True, words_loaded_over_mesh=nload, scheduler=tp.stats,
                   total_cycles=res["cycles"], host_flits_received=res["received"], simulation_seconds=round(sim_s, 1),
                   device_model_seconds=round(t_model, 1),
                   cycles_per_position_incl_logits_readback=span, logits_readback_cycles=readback,
                   cycles_per_position_without_logits_readback=compute,
                   single_engine_cycles_per_position=single)
        if single:
            out["speedup_vs_single_engine_cycles"] = [round(single[t] / compute[t - 1], 3)
                                                      for t in range(1, len(cd_cyc)) if single[t]]
        d = os.path.join(ROOT, "results", "full_model")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "qwen2_5_0_5b_multi_engine.json"), "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    unittest.main()
