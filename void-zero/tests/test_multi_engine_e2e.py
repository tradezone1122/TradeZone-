#!/usr/bin/env python3
"""Q6 integration: the whole VOID path on the MULTI-ENGINE top.

    VOID LANG (lang/olmoe.void: attention_block + moe, unmodified) -> voidc -> VZX -> tools/vz_vzx2h2.py -> VZX-H v2
      -> tools/vz_tp.py (tensor-parallel scheduler: every QMVD split by rows over 3 engines, x broadcast and y gathered
         engine-to-engine over the mesh; attention, routing, norms, element-wise ops on engine 0)
      -> rtl/vz_multi_engine2.sv (2 x 2 VC mesh, host port + 3 x engine2, each with its own AXI weight / data ports),
         HDL simulation (Verilator)
      -> one OLMoE-1B-7B decoder layer (layer 3, real Q4-AW weights, real expert routing), 3 decode positions.

Acceptance (unchanged from the single-engine test tests/test_e2e_hw_path.py, plus the whole memory):
  * the layer output read back by the host at every position == the single-engine device model
    (tools/vz_a5.py seq2_exec, un-split program) bit for bit;
  * engine 0's ENTIRE data memory after the 3 positions (KV cache, routing results, every intermediate) == the
    single-engine model bit for bit (read back over the mesh);
  * vs the C runtime's full-model hidden state after layer 3: rel < 1e-5;
  * every DONE with status 0, every COPYDONE without refusal, nothing dropped, no timeout.
Labels: HDL-SIM (cycles of this configuration and testbench memory models; no frequency; not hardware); the C runtime
is MEASURED-CPU. If the model files are absent the test is SKIPPED with reason BLOCKED (never counted as PASS).

Four runs, the same acceptance for all:
  * Q6 protocol (DDW 32, one COPY per destination, one WR per word, programs re-loaded for every step)
    -> results/a_items/multi_engine_e2e.json;
  * R2 protocol (DDW 64 engines: two-word data flits; COPYM multicast broadcast; WR2 host writes; resident programs
    started by pc; descriptor diffs) -> results/a_items/multi_engine_e2e_r2.json;
  * R2 protocol + expert-parallel placement of the routed experts -> results/a_items/multi_engine_e2e_r2_ep.json;
  * the same on a 2 x 4 mesh (7 engines) -> results/a_items/multi_engine_e2e_r2_ep_7.json.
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
sys.path.insert(0, os.path.join(ROOT, "tests"))
import vz_a5 as A  # noqa: E402
import vz_multi as MU  # noqa: E402
import vz_tp as TP  # noqa: E402
from test_e2e_hw_path import LAYER, T, TOK, VZM, layer_source  # noqa: E402

HAVE = os.path.exists(VZM) and os.path.exists(TOK) and shutil.which("verilator") is not None
AW = 18


@unittest.skipUnless(HAVE, "BLOCKED: OLMoE model / token files or verilator not present")
class TestMultiEngineEndToEnd(unittest.TestCase):
    def test_olmoe_layer_tensor_parallel_3_engines(self):
        self._layer(32, "multi_engine_e2e.json")

    def test_olmoe_layer_tensor_parallel_3_engines_r2(self):
        self._layer(64, "multi_engine_e2e_r2.json", multicast=True, two=True, resident=True, diff=True)

    def test_olmoe_layer_r2_expert_parallel(self):
        """R2 + expert-parallel placement (tools/vz_tp.py ep): every routed expert's whole FFN on one engine, 3 at a
        time; the 8th-slot remainder tensor-parallel. Same acceptance (bit-exact output and whole memory)."""
        self._layer(64, "multi_engine_e2e_r2_ep.json", multicast=True, two=True, resident=True, diff=True, ep=True)

    def test_olmoe_layer_r2_expert_parallel_7_engines(self):
        """R2 scaling point: the same layer on a 2 x 4 mesh (host + 7 engines), R2 protocol + expert-parallel
        placement (7 slots in one round, the 8th tensor-parallel over 7 engines). Same acceptance."""
        self._layer(64, "multi_engine_e2e_r2_ep_7.json", X=2, Y=4, multicast=True, two=True, resident=True, diff=True,
                    ep=True)

    def _layer(self, ddw, out_name, X=2, Y=2, **opts):
        import vz_a5_olmoe as O
        import vz_vzx2h2 as X2
        from voidc.voidc import compile_source
        tmp = tempfile.mkdtemp(prefix="mee2e_")
        self.addCleanup(shutil.rmtree, tmp, True)
        tokens = np.load(TOK)[:T].astype(np.int32)
        h3, h4 = O.run_c(tokens)
        vzx_path = os.path.join(tmp, "layer.vzx")
        compile_source(layer_source(), vzx_path, entry=f"layer{LAYER}", model_override=VZM)
        tr = X2.Translator(vzx_path, VZM, os.path.join(tmp, "ext.bin"), AW=AW, max_pos=8)
        mem0 = tr.finalize()
        extb = A.read_bytes(tr.ext_path)
        xin, xout = tr.reg[tr.p["in_reg"]], tr.reg[tr.p["out_reg"]]
        D = tr.p["regs"][tr.p["out_reg"]]["cols"]

        # host script + single-engine reference, position by position
        NE = X * Y - 1
        tp = TP.TPHost(NE=NE, X=X, Y=Y, **opts)
        ref = mem0.copy()
        nload = tp.write_nonzero(0, mem0)
        prog_len, ref_vpu, out_ref = [], [], []
        for t in range(T):
            prog, dsc = tr.program(t)
            data = tr.position_data(t)
            data[xin] = h3[t].astype(np.float32).view(np.uint32).tolist()
            for a, w in list(dsc.items()) + list(data.items()):
                ref[a:a + len(w)] = w
                tp.write(0, a, w)
            before = ref.copy()
            tp.run_program(prog, before)
            ms = A.seq2_exec(ref, prog, extb, L=16, DMAX=2048)
            self.assertEqual(ms["err"], "done")
            for ins in prog:
                if ins >> 120 == TP.QMVD:                          # descriptors are never written by the engine
                    da = (ins >> 80) & 0xFFFF
                    self.assertTrue(np.array_equal(ref[da:da + 11], before[da:da + 11]))
            prog_len.append(len(prog))
            ref_vpu.append(ms["vpu_cycles"])
            tp.read(0, xout, D, tag=10 + t)
            tp.wait_reads()
            out_ref.append(ref[xout:xout + D].copy())
        if opts.get("ep"):                                        # EP really used, never silently TP only
            self.assertGreater(tp.stats["ep_groups"], 0)
            self.assertEqual(tp.stats["ep_rejected"], 0)
        N = 1 << AW
        tp.read(0, 0, N, tag=1)                                   # engine 0's whole data memory over the mesh
        tp.wait_reads()

        exe = MU.compile_multi(X=X, Y=Y, AW=AW, L=16, DMAX=2048, IAW=9, QACT_AW=5, DDW=ddw)
        t0 = time.time()
        rx, _, res, eng, so = MU.run_multi(exe, tp.h, tr.ext_path, maxcyc=400000000)
        sim_s = time.time() - t0
        self.assertEqual(res["timeout"], 0, so[-2000:])
        self.assertEqual(res["dropped"], 0)
        dones = [f for _, f in rx if f["cmd"] == MU.DONE]
        self.assertEqual(len(dones), tp.n[MU.DONE])
        self.assertTrue(all(f["d0"] == 0 for f in dones), [f for f in dones if f["d0"]][:3])
        cds = [f for _, f in rx if f["cmd"] == MU.CDONE]
        self.assertEqual(len(cds), tp.n[MU.CDONE])
        self.assertTrue(all(f["d0"] == 0 for f in cds))
        self.assertTrue(all(e["refused"] == 0 for e in eng))
        rd = {}
        for c, f in rx:
            if f["cmd"] == MU.RDATA:
                self.assertEqual(f["d0"], 0)
                rd[(f["tag"], f["addr"])] = f["d1"]
        rows = []

        def rel(a, b):
            return float(np.abs(a - b).max() / np.abs(b).max())
        for t in range(T):
            got = np.array([rd[(10 + t, xout + i)] for i in range(D)], np.uint32)
            self.assertTrue(np.array_equal(got, out_ref[t]), f"position {t}: multi-engine output != single-engine model")
            r = rel(got.view(np.float32).astype(np.float64), h4[t].astype(np.float64))
            self.assertLess(r, 1e-5)
            rows.append(dict(pos=t, engine_instructions_single=prog_len[t], bit_exact_vs_single_engine_model=True,
                             rel_vs_c_full_model_h4=r))
        full = np.array([rd[(1, a)] for a in range(N)], np.uint32)
        self.assertTrue(np.array_equal(full, ref), "engine 0 memory != single-engine model memory")

        # cycles: the DONE flits carry each run's engine cycles; the busiest engine per QMVD step
        single = None
        p = os.path.join(ROOT, "results", "e2e_hw", "e2e_hw_path.json")
        if os.path.exists(p):
            single = [r["cycles"] for r in json.load(open(p))["positions"]]
        out = dict(label="HDL-SIM (Verilator): VOID LANG -> voidc -> VZX -> vz_vzx2h2 -> VZX-H v2 -> vz_tp (tensor "
                         f"parallel) -> rtl/vz_multi_engine2.sv ({X} x {Y} VC mesh, {NE} x engine2); testbench AXI "
                         "memory models (latency 0); cycles only, no frequency, not hardware",
                   model=os.path.basename(VZM), layer=LAYER, tokens=tokens.tolist(), engines=NE, mesh=[X, Y],
                   engine_ddw=ddw,
                   protocol_options=dict(multicast=False, two=False, resident=False, diff=False, **opts)
                   if not opts else opts,
                   words_loaded_over_mesh=nload, scheduler=tp.stats, total_cycles_incl_load_and_readback=res["cycles"],
                   host_flits_received=res["received"], simulation_seconds=round(sim_s, 1), positions=rows,
                   whole_memory_bit_exact=True,
                   single_engine_cycles_per_position_e2e_hw_path=single,
                   engine_busy_cycles_from_done_flits=[int(f["d1"]) for f in dones])
        # per-position wall-cycle span on the mesh: from the first host flit of the position to its output read
        rd_cyc = {}
        for c, f in rx:
            if f["cmd"] == MU.RDATA and 10 <= f["tag"] < 10 + T:
                rd_cyc.setdefault(f["tag"] - 10, c)
        out["first_output_read_cycle_per_position"] = [rd_cyc[t] for t in range(T)]
        # positions 1.. : the span between consecutive output reads = one whole decode position on the mesh (host
        # writes of the position data, every segment / QMVD step, broadcasts and gathers); position 0 also holds the
        # initial memory load, so it is not compared
        span = [rd_cyc[t] - rd_cyc[t - 1] for t in range(1, T)]
        out[f"cycles_per_position_{NE}_engines"] = span
        if single:
            out["speedup_vs_single_engine"] = [round(single[t] / span[t - 1], 3) for t in range(1, T)]
        d = os.path.join(ROOT, "results", "a_items")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, out_name), "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    unittest.main()
