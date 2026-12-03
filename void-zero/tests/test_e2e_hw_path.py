"""Integrated end-to-end test of the whole VOID path, hardware side:

    VOID LANG (lang/olmoe.void, unmodified functions attention_block / moe)
      -> voidc (parser, IR, passes, codegen)          -> VZX
      -> tools/vz_vzx2h2.py (translation, no hand-written engine program)  -> VZX-H v2
      -> rtl/vz_engine2.sv in HDL simulation (Verilator): sequencer, SIMD VPU, QMV unit with AXI weight streaming,
         attention engine with KV cache, MoE routing (parallel top-k) and combine, multi-outstanding DMA
      -> output of one OLMoE-1B-7B decoder layer (layer 3, real Q4-AW weights), 3 decode positions.

Compared with
  (a) the bit-exact model of the device (tools/vz_a5.py seq2_exec)               -> identical bit for bit;
  (b) the C runtime executing the SAME compiled VZX file on the CPU               -> rel < 1e-5 (measured, reported);
  (c) the C runtime's full-model hidden state after layer 3 (olmoe_h4)           -> rel < 1e-5.
Inputs: the C runtime's residual stream after layers 0..2 for 3 real tokens.

Labels: the C runtime is MEASURED-CPU; the engine is HDL-SIM (cycles, no frequency, not hardware).
If the model files are absent the test is SKIPPED with reason BLOCKED (never counted as PASS).
"""
import json
import os
import shutil
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_a5 as A  # noqa: E402

VZM = "/home/user/models/vzm/olmoe-1b-7b-q4aw.vzm"
TOK = "/home/user/models/data/olmoe_en_wiki_eval.npy"
HAVE = os.path.exists(VZM) and os.path.exists(TOK)
LAYER, T = 3, 3


def layer_source():
    src = open(os.path.join(ROOT, "lang", "olmoe.void")).read().split("// M5 entry")[0]
    src = src.replace("olmoe-1b-7b-q4.vzm", os.path.basename(VZM))
    src += (f"\nentry layer{LAYER}(x: tensor<f32, [T, d]>) -> tensor<f32, [T, d]> exact {{\n"
            f"    let y = x + attention_block(x, {LAYER});\n    return y + moe(y, {LAYER});\n}}\n")
    return src


@unittest.skipUnless(HAVE, "BLOCKED: OLMoE model / token files not present")
class TestEndToEndHardwarePath(unittest.TestCase):
    def test_olmoe_layer_compiled_translated_simulated(self):
        import vz_a5_olmoe as O
        import vz_lib
        import vz_vzx2h2 as X2
        from voidc.voidc import compile_source
        tmp = tempfile.mkdtemp(prefix="e2ehw_")
        self.addCleanup(shutil.rmtree, tmp, True)
        tokens = np.load(TOK)[:T].astype(np.int32)
        h3, h4 = O.run_c(tokens)                                   # C runtime, full model, layers 0..2 / 0..3

        # 1. VOID LANG -> voidc -> VZX
        vzx_path = os.path.join(tmp, "layer.vzx")
        _, info, _ = compile_source(layer_source(), vzx_path, entry=f"layer{LAYER}", model_override=VZM)
        # 2. the C runtime runs that VZX file (reference for the same program)
        m = vz_lib.Model(VZM)
        rt = vz_lib.Runtime(vzx_path, m, max_t=64, max_seq=64)
        rt.set_input(info["inputs"]["x"], np.ascontiguousarray(h3, np.float32))
        c_out = rt.run(T=T, out_all=True).astype(np.float64)
        rt.close()
        m.close()
        # 3. VZX -> VZX-H v2 (generated) -> engine2 HDL simulation, position by position
        tr = X2.Translator(vzx_path, VZM, os.path.join(tmp, "ext.bin"), AW=18, max_pos=8)
        mem = tr.finalize()
        extb = A.read_bytes(tr.ext_path)
        exe = A.compile_engine2(18, 16, 2048)
        ref = mem.copy()
        xin, xout = tr.reg[tr.p["in_reg"]], tr.reg[tr.p["out_reg"]]
        D = tr.p["regs"][tr.p["out_reg"]]["cols"]
        rows = []
        for t in range(T):
            prog, dsc = tr.program(t)
            data = tr.position_data(t)
            data[xin] = h3[t].astype(np.float32).view(np.uint32).tolist()
            for mm in (mem, ref):
                for a, w in list(dsc.items()) + list(data.items()):
                    mm[a:a + len(w)] = w
            ms = A.seq2_exec(ref, prog, extb, L=16, DMAX=2048)
            out, st, _, _ = A.run_tb_engine2(mem, prog, tr.ext_path, AW=18, L=16, DMAX=2048, exe=exe)
            self.assertEqual(st["err"], 0, st)
            self.assertEqual(ms["err"], "done")
            bit = bool(np.array_equal(out, ref))
            dev = out[xout:xout + D].view(np.float32).astype(np.float64)

            def rel(a, b):
                return float(np.abs(a - b).max() / np.abs(b).max())
            row = dict(pos=t, engine_instructions=len(prog), cycles=st["cycles"], vpu_cycles=st["vpu_cycles"],
                       qmv_cycles=st.get("qmv_cycles"), dma_cycles=st.get("dma_cycles"), att_cycles=st.get("att_cycles"),
                       bit_exact_vs_model=bit, vpu_cycles_match_model=st["vpu_cycles"] == ms["vpu_cycles"],
                       rel_vs_c_runtime_same_vzx=rel(dev, c_out[t]), rel_vs_c_full_model_h4=rel(dev, h4[t]))
            rows.append(row)
            self.assertTrue(bit, f"position {t}: engine != model")
            self.assertTrue(row["vpu_cycles_match_model"])
            self.assertLess(row["rel_vs_c_runtime_same_vzx"], 1e-5)
            self.assertLess(row["rel_vs_c_full_model_h4"], 1e-5)
            mem = out.copy()
            ref = out.copy()
        vzx_ops = {}
        for ins in tr.insts:
            vzx_ops[ins["op"]] = vzx_ops.get(ins["op"], 0) + 1
        res = dict(label="E2E: VOID LANG -> voidc -> VZX -> vz_vzx2h2 -> VZX-H v2 -> rtl/vz_engine2.sv (HDL-SIM, "
                         "Verilator); C runtime = MEASURED-CPU reference. Cycles only, no frequency, not hardware.",
                   model=os.path.basename(VZM), layer=LAYER, tokens=tokens.tolist(), vzx_instructions=len(tr.insts),
                   vzx_ops=vzx_ops, ext_image_bytes=len(extb), positions=rows)
        os.makedirs(os.path.join(ROOT, "results", "e2e_hw"), exist_ok=True)
        with open(os.path.join(ROOT, "results", "e2e_hw", "e2e_hw_path.json"), "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    unittest.main()
