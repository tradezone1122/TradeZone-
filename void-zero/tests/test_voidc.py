#!/usr/bin/env python3
"""Phase 9 M2-M4: VOID LANG front-end (lexer, parser, types), VOID IR passes and VZX code generation.

    python3 tests/test_voidc.py
"""
import ctypes as C
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_import  # noqa: E402
import vz_lib  # noqa: E402
from voidc import vzx  # noqa: E402
from voidc.lexer import CompileError, lex  # noqa: E402
from voidc.parser import parse  # noqa: E402
from voidc.voidc import compile_source  # noqa: E402

VZM = "/home/user/models/vzm/olmoe-1b-7b-q4.vzm"
HEAD = f'model "{VZM}";\nconst d = model.d_model;\nconst ff = model.exp_ff;\n'
W = ('weight gate[l][e] : tensor<q4g64, [ff, d]> from "blk.{l}.exp.{e}.w_gate";\n'
     'weight up[l][e] : tensor<q4g64, [ff, d]> from "blk.{l}.exp.{e}.w_up";\n'
     'weight down[l][e] : tensor<q4g64, [d, ff]> from "blk.{l}.exp.{e}.w_down";\n')


class TestFrontEnd(unittest.TestCase):
    def test_lexer(self):
        toks = [(t.kind, t.text) for t in lex('let x = matmul(a, W[3]) * 2.5; // c\n->..@')]
        self.assertIn(("kw", "let"), toks)
        self.assertIn(("float", "2.5"), toks)
        self.assertIn(("op", "->"), toks)
        self.assertIn(("op", ".."), toks)
        self.assertEqual(toks[-1][0], "eof")
        with self.assertRaises(CompileError):
            lex("let x = $;")

    def test_parser_structure(self):
        p = parse(HEAD + W + "fn f(x: tensor<f32,[T,d]>, l: int) -> tensor<f32,[T,d]> exact { return x; }\n"
                  "entry main(x: tensor<f32,[T,d]>) -> tensor<f32,[T,d]> exact { for i in 0 .. 3 { x = f(x, i); } return x; }")
        self.assertEqual(p.model, VZM)
        self.assertEqual([c[0] for c in p.consts], ["d", "ff"])
        self.assertEqual([w[0] for w in p.weights], ["gate", "up", "down"])
        self.assertEqual([f.name for f in p.fns], ["f", "main"])
        self.assertTrue(p.fns[1].entry)

    def test_syntax_errors_have_positions(self):
        with self.assertRaisesRegex(CompileError, r"^\d+:\d+: expected"):
            parse("entry main(x: tensor<f32,[T,4]>) -> tensor<f32,[T,4]> { return x }")


@unittest.skipUnless(os.path.exists(VZM), "OLMoE model not available")
class TestCompiler(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="voidc_")
        cls.m = vz_lib.Model(VZM, mode=vz_lib.MODE_RAM, max_seq=64)
        _, ents = vz_import.read_vzm(VZM)
        cls.ents = {e["name"]: e for e in ents}
        cls.mm = np.memmap(VZM, dtype=np.uint8, mode="r")

    @classmethod
    def tearDownClass(cls):
        cls.m.close()

    def compile(self, body, name="p"):
        out = os.path.join(self.tmp, name + ".vzx")
        p, meta, irt = compile_source(HEAD + W + body, out)
        return out, meta, irt

    def bad(self, body, pattern):
        with self.assertRaisesRegex(CompileError, pattern):
            self.compile(body)

    def test_type_errors(self):
        x = "entry main(x: tensor<f32,[T,d]>) -> tensor<f32,[T,d]> exact { "
        self.bad(x + "return matmul(x, down[0][0]); }", "x has 2048 columns, weight expects 1024")
        self.bad(x + "return x + matmul(x, gate[0][0]); }", "shapes/dtypes differ")
        self.bad(x + "return matmul(x, gate[0][999]); }", "not in model")
        self.bad(x + "return y; }", "unknown name 'y'")
        self.bad(x + "return matmul(x, gate[0]); }", "expected a weight")
        self.bad(x + "return frob(x); }", "unknown function 'frob'")
        self.bad("weight g : tensor<q8g64, [ff, d]> from \"blk.0.exp.0.w_gate\";\n" + x + "return matmul(x, g); }",
                 "declared dtype q8g64, the model stores q4g64")
        self.bad("weight g : tensor<q4g64, [d, d]> from \"blk.0.exp.0.w_gate\";\n" + x + "return matmul(x, g); }",
                 "declared shape")
        self.bad("fn a(x: tensor<f32,[T,d]>) -> tensor<f32,[T,d]> approx { return x; }\n" + x + "return a(x); }",
                 "approx and cannot be called from an exact")
        self.bad(x + "return output_rows(x); }", "returns f32\\[OUT")
        self.bad("entry main(x: tensor<f32,[T,d]>) -> tensor<f32,[OUT,d]> exact { return output_rows(x); }",
                 "output_rows\\(\\) must feed a matmul")

    def test_fusion_dce_regalloc(self):
        out, meta, irt = self.compile(
            "entry main(x: tensor<f32,[T,d]>) -> tensor<f32,[T,d]> exact {"
            " let unused = matmul(x, gate[1][1]);"
            " return matmul(silu(matmul(x, gate[3][7])) * matmul(x, up[3][7]), down[3][7]); }")
        r = meta["report"]
        self.assertEqual(r["fuse"]["silu_mul"], 1)
        self.assertGreaterEqual(r["dce"]["removed"], 1)
        self.assertNotIn("gate[1][1]", irt)
        self.assertNotIn("blk.1.exp.1", irt)
        self.assertEqual([i["op"] for i in vzx.read(out)["insts"]], ["QMV", "QMV", "MAP", "QMV", "END"])
        self.assertLess(r["codegen"]["registers"], r["codegen"]["values"])

    def blob_mm(self, name, X):
        e = self.ents[name]
        b = bytes(self.mm[e["offset"]:e["offset"] + e["nbytes"]])
        Y = np.zeros((X.shape[0], e["shape"][0]), np.float32)
        X = np.ascontiguousarray(X, np.float32)
        fp = lambda a: a.ctypes.data_as(C.POINTER(C.c_float))
        vz_lib.lib().vz_matmul_blob(e["dtype"], b, e["shape"][0], e["shape"][1], fp(X), X.shape[0], fp(Y))
        return Y

    def test_compiled_equals_hand_assembled_and_kernels(self):
        src = open(os.path.join(ROOT, "lang", "expert.void")).read()
        out = os.path.join(self.tmp, "expert.vzx")
        _, meta, _ = compile_source(src, out)
        # hand-assembled equivalent (M1 assembler)
        p = vzx.Program()
        x, g, u, y = p.reg("x", 2048), p.reg("g", 1024), p.reg("u", 1024), p.reg("y", 2048)
        p.out_reg = y
        p.ins("QMV", (g, x), (p.weight("blk.3.exp.7.w_gate"),))
        p.ins("QMV", (u, x), (p.weight("blk.3.exp.7.w_up"),))
        p.ins("MAP", (u, g, u), (vzx.MAP_FN["silu_mul"],))
        p.ins("QMV", (y, u), (p.weight("blk.3.exp.7.w_down"),))
        p.ins("END")
        hand = p.save(os.path.join(self.tmp, "hand.vzx"))
        X = np.random.default_rng(3).standard_normal((9, 2048)).astype(np.float32)
        a = vz_lib.Runtime(out, self.m, max_t=16, max_seq=16)
        b = vz_lib.Runtime(hand, self.m, max_t=16, max_seq=16)
        a.set_input(meta["inputs"]["x"], X)
        b.set_input(x, X)
        ya, yb = a.run(T=9), b.run(T=9)
        self.assertTrue(np.array_equal(ya, yb))
        # the down-projection input reconstructed from kernels: matmuls are bit-exact against vz_matmul_blob
        G, U = self.blob_mm("blk.3.exp.7.w_gate", X), self.blob_mm("blk.3.exp.7.w_up", X)
        self.assertTrue(np.array_equal(b.get(g), G))
        a.close()
        b.close()

    def test_unroll_and_inline(self):
        out, meta, irt = self.compile(
            "fn step(x: tensor<f32,[T,d]>, e: int) -> tensor<f32,[T,d]> exact {"
            " return x + matmul(silu(matmul(x, gate[0][e])) * matmul(x, up[0][e]), down[0][e]); }\n"
            "entry main(x: tensor<f32,[T,d]>) -> tensor<f32,[T,d]> exact { for e in 0 .. 4 { x = step(x, e); } return x; }")
        ops = [i["op"] for i in vzx.read(out)["insts"]]
        self.assertEqual(ops.count("QMV"), 12)
        self.assertEqual(ops.count("MAP"), 8)
        for e in range(4):
            self.assertIn(f"blk.0.exp.{e}.w_down", irt)

    def test_moe_program_compiles_with_bank_placement(self):
        out = os.path.join(self.tmp, "moe7.vzx")
        _, meta, irt = compile_source(open(os.path.join(ROOT, "lang", "olmoe.void")).read(), out, entry="moe_layer_7")
        self.assertEqual(meta["report"]["placement"]["ndp_regions"], 1)
        ins = vzx.read(out)["insts"]
        dsp = [i for i in ins if i["op"] == "DSP"][0]
        self.assertEqual(dsp["imm"][3] & 1, 1)
        end = [i["op"] for i in ins].index("END")
        self.assertEqual(dsp["imm"][1], end + 1)                 # region right after END

    def test_bank_region_must_be_executable_by_bank(self):
        src = open(os.path.join(ROOT, "lang", "olmoe.void")).read().replace(
            "return matmul(silu(matmul(xe, w_gate)) * matmul(xe, w_up), w_down);",
            "return matmul(matmul(xe, w_up) * matmul(xe, w_gate), w_down);")
        with self.assertRaisesRegex(CompileError, "@bank must use the SwiGLU expert region"):
            compile_source(src, os.path.join(self.tmp, "x.vzx"), entry="moe_layer_7")
        # the same region on the host is fine
        compile_source(src.replace("@bank from", "from"), os.path.join(self.tmp, "y.vzx"), entry="moe_layer_7")


if __name__ == "__main__":
    unittest.main(verbosity=2)
