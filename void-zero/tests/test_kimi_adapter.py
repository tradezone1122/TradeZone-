#!/usr/bin/env python3
"""S5: Kimi K3.1 Pro adapter (tools/vz_kimi.py) — metadata level and fixtures. The model itself was NOT converted
or run (1.56 TB checkpoint, no storage here); these tests prove only what they state:
  * the config parser: 93 layers = 69 KDA + 24 MLA; the config's layer lists are 1-based (checked against the index)
  * the tensor plan covers the REAL index exactly (497 172 text tensors, 0 missing, 0 unexpected) and matches dtype and
    shape of every text tensor in 4 REAL shard headers (range-read)
  * MXFP4 pass-through: compressed-tensors packing (written independently here) -> VZ_DT_MXFP4 blob decodes to the same
    values; a REAL expert slice (64 rows of layer 1 / expert 0 / w1) decodes to a plausible distribution
  * a Kimi-shaped MoE block in VZX v2 (sigmoid routing with bias, latent down-projection + norm, MXFP4 experts,
    latent up-projection, 2 fused shared experts) equals an independent numpy computation — with SiLU standing in for
    `situ`, whose definition is not available (so this is NOT Kimi's exact FFN)

    python3 tests/test_kimi_adapter.py
"""
import gzip
import json
import os
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
sys.path.insert(0, os.path.join(ROOT, "tests"))
import vz_import as I  # noqa: E402
import vz_kimi as K  # noqa: E402
import vz_lib  # noqa: E402
from voidc import vzx  # noqa: E402

CFG = os.path.join(ROOT, "results", "final", "kimi_k31_pro_config.json")
S5 = os.path.join(ROOT, "results", "s5")
def _load(p):
    with open(p) as f:
        return json.load(f)


E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6])


def ct_pack_mxfp4(w):
    """compressed-tensors style MXFP4 packing, written from the format description (not from vz_import):
    per 32-block scale exponent e = floor(log2(absmax)) - 2 (E8M0, bias 127); code = nearest E2M1 magnitude + sign bit 8;
    element 2i -> low nibble, 2i+1 -> high nibble"""
    M, Kd = w.shape
    b = w.reshape(M, Kd // 32, 32)
    amax = np.abs(b).max(-1)
    e = np.where(amax > 0, np.floor(np.log2(np.maximum(amax, 1e-30))) - 2, -127).astype(np.int32)
    e8 = np.clip(e + 127, 0, 254).astype(np.uint8)
    x = b / np.ldexp(1.0, e8.astype(np.int32) - 127)[..., None]
    mag = np.abs(E2M1[:8])
    idx = np.abs(np.abs(x)[..., None] - mag).argmin(-1)
    code = (idx + 8 * (x < 0)).astype(np.uint8).reshape(M, Kd)
    packed = (code[:, 0::2] | (code[:, 1::2] << 4)).astype(np.uint8)
    deq = (E2M1[code] * np.repeat(np.ldexp(1.0, e8.astype(np.int32) - 127), 32, axis=1)).astype(np.float32)
    return packed, e8, deq


class TestKimiMetadata(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.c = K.KimiConfig(_load(CFG))
        cls.plan = K.tensor_plan(cls.c)

    def test_config(self):
        c = self.c
        self.assertEqual((c.L, len(c.kda), len(c.full_attn), len(c.dsa)), (93, 69, 24, 24))
        self.assertEqual((c.E, c.topk, c.n_shared, c.latent, c.exp_ff), (896, 16, 2, 3584, 3072))
        self.assertEqual(c.full_attn[:3], [3, 7, 11])
        self.assertEqual(c.dsa, c.full_attn)
        self.assertEqual(c.attn_kind(0), "kda")
        self.assertEqual(c.ffn_kind(0), "dense")
        self.assertEqual(c.ffn_kind(1), "moe")

    def test_layer_lists_are_one_based(self):
        """the MLA tensors (kv_b_proj) sit exactly at the 0-based layers derived from the 1-based config lists"""
        names = gzip.open(os.path.join(S5, "kimi_index_names.txt.gz"), "rt").read().split("\n")
        import re
        mla = sorted(int(re.search(r"layers\.(\d+)\.", n).group(1)) for n in names if n.endswith("self_attn.kv_b_proj.weight"))
        self.assertEqual(mla, self.c.full_attn)

    def test_plan_covers_real_index(self):
        names = gzip.open(os.path.join(S5, "kimi_index_names.txt.gz"), "rt").read().split("\n")
        r = K.check_index(self.plan, names)
        self.assertEqual((r["planned"], r["in_index"], r["n_missing"], r["n_extra"]), (497172, 497172, 0, 0))

    def test_plan_matches_real_headers(self):
        d = os.path.join(S5, "headers")
        tot = 0
        for f in sorted(os.listdir(d)):
            r = K.check_header(self.plan, _load(os.path.join(d, f)))
            self.assertEqual(r["n_mismatches"], 0, (f, r["mismatches"][:3]))
            tot += r["checked"]
        self.assertEqual(tot, 10835)

    def test_memory_arithmetic(self):
        m = K.memory(self.c)
        self.assertEqual(m["routed_expert_params_read_per_token"], 16 * 3 * 3584 * 3072 * 92)
        # checkpoint size from the plan vs the index metadata total (1 561 217 377 280 bytes incl. the vision tower)
        self.assertLess(m["total_checkpoint_bytes"], 1561217377280)
        self.assertGreater(m["total_checkpoint_bytes"], 0.99 * 1561217377280)
        self.assertEqual(m["cache_bytes_per_token_f32"], 24 * 576 * 4 + 24 * 128 * 4)

    def test_program_plan_marks_status(self):
        # every op carries a status; ops that exist only as C kernels (src/vz_kimi.c) are labelled KERNEL, never
        # AVAILABLE (they are not VZX opcodes of the runtime interpreter yet)
        p = K.program_plan(self.c)
        flat = [(o, s) for v in p.values() for o, s in v]
        self.assertTrue(all(s.split()[0] in ("AVAILABLE", "KERNEL", "MISSING") for _, s in flat))
        for name in ("situ", "attnres", "conv", "gate", "l2 norm", "latent cache"):
            hit = [s for o, s in flat if name in o.lower().replace("-", "").replace(" ", " ")]
            self.assertTrue(hit, name)
        for key in ("vz_k_situ_mul", "vz_k_attn_res", "vz_k_conv", "vz_k_gate", "vz_mla_sparse"):
            self.assertTrue(any(key in s and s.startswith("KERNEL") for _, s in flat), key)


class TestKimiMxfp4(unittest.TestCase):
    def test_repack_equals_independent_packing(self):
        r = np.random.default_rng(0)
        w = (r.standard_normal((48, 256)) * 0.03).astype(np.float32)
        packed, e8, deq = ct_pack_mxfp4(w)
        blob = K.repack_mxfp4(packed, e8)
        got = I.dequant_mxfp4(blob, 48, 256)
        self.assertTrue(np.array_equal(got, deq))
        with self.assertRaises(ValueError):
            K.repack_mxfp4(packed, e8[:, :-1])

    def test_real_expert_slice(self):
        z = np.load(os.path.join(S5, "kimi_l1_e0_w1_rows0_63.npz"))
        p, s = z["weight_packed"], z["weight_scale"]
        self.assertEqual((p.shape, s.shape), ((64, 1792), (64, 112)))
        w = I.dequant_mxfp4(K.repack_mxfp4(p, s), 64, 3584)
        self.assertTrue(np.isfinite(w).all())
        self.assertLess(abs(float(w.mean())), 1e-3)                    # signs balanced
        self.assertTrue(0.005 < float(w.std()) < 0.1)                  # ~ 1/sqrt(3584) scale, not off by 2^k
        mag = (np.concatenate([p & 15, p >> 4], 1) & 7).reshape(64, -1)
        blocks = np.stack([p & 15, p >> 4], -1).reshape(64, 112, 32) & 7
        self.assertGreaterEqual(int(blocks.max(-1).min()), 4)          # every block's max uses the top codes (MX scaling)
        self.assertEqual(mag.size, 64 * 3584)


class TestKimiMoeBlockVzx(unittest.TestCase):
    """d = 128, latent 64, 8 experts (MXFP4, ff 64), top-2 sigmoid routing with bias, 2 fused shared experts (ff 2x32)"""

    def test_block(self):
        from test_vz import write_tiny_olmoe
        tmp = tempfile.mkdtemp(prefix="kimimoe_")
        dd = os.path.join(tmp, "m")
        os.makedirs(dd)
        write_tiny_olmoe(dd)
        base = os.path.join(tmp, "base.vzm")
        I.build(dd, base, "f32", verify=False)
        r = np.random.default_rng(1)
        d, lat, ff, E, k, sf = 128, 64, 64, 8, 2, 64
        W = dict(router=(r.standard_normal((E, d)) * 0.3).astype(np.float32), bias=(r.standard_normal(E) * 0.2).astype(np.float32),
                 lat_down=(r.standard_normal((lat, d)) * 0.1).astype(np.float32), lat_norm=(1 + 0.1 * r.standard_normal(lat)).astype(np.float32),
                 lat_up=(r.standard_normal((d, lat)) * 0.1).astype(np.float32),
                 sh_g=(r.standard_normal((sf, d)) * 0.1).astype(np.float32), sh_u=(r.standard_normal((sf, d)) * 0.1).astype(np.float32),
                 sh_d=(r.standard_normal((d, sf)) * 0.1).astype(np.float32))
        ext = {"k.router": W["router"], "k.router_bias": W["bias"], "k.lat_down": W["lat_down"], "k.lat_norm": W["lat_norm"],
               "k.lat_up": W["lat_up"], "k.sh.w_gate": W["sh_g"], "k.sh.w_up": W["sh_u"], "k.sh.w_down": W["sh_d"]}
        exp = {}
        for e in range(E):
            for nm, sh in (("w_gate", (ff, lat)), ("w_up", (ff, lat)), ("w_down", (lat, ff))):
                packed, e8, deq = ct_pack_mxfp4((r.standard_normal(sh) * 0.1).astype(np.float32))
                ext[f"k.exp.{e}.{nm}"] = (I.DT_MXFP4, K.repack_mxfp4(packed, e8), sh)
                exp[(e, nm)] = deq.astype(np.float64)
        vzm = os.path.join(tmp, "kimi_moe.vzm")
        I.add_tensors(base, vzm, ext)
        p = vzx.Program(topk=k)
        x, lg = p.reg("x", d), p.reg("lg", E)
        ids, wt = p.reg("ids", k, dtype=vzx.I32), p.reg("w", k)
        xl, xln, yl, out = p.reg("xl", lat), p.reg("xln", lat), p.reg("yl", lat), p.reg("out", d)
        xe, ye = p.reg("xe", lat, rows=vzx.ROWS_N), p.reg("ye", lat, rows=vzx.ROWS_N)
        ga, up = p.reg("ga", ff, rows=vzx.ROWS_N), p.reg("up", ff, rows=vzx.ROWS_N)
        sg, su, sh = p.reg("sg", sf), p.reg("su", sf), p.reg("sh", d)
        p.in_reg, p.out_reg = x, out
        p.ins("QMV", (lg, x), (p.weight("k.router"),))
        p.ins("SROUTE", (ids, wt, lg), (k, p.weight("k.router_bias"), 1.0, 1 | 1 << 8 | 1 << 16))
        p.ins("QMV", (xl, x), (p.weight("k.lat_down"),))
        p.ins("NORM", (xln, xl), (p.weight("k.lat_norm"), 0, *vzx.Program.dbl(1e-5)))
        es = p.expert_set("k.exp.%d.", ["w_gate", "w_up", "w_down"], 0)
        dsp = p.ins("DSP", (yl, xln, ids, wt, xe, ye), (es, 0, 4, 0))
        p.ins("QMV", (out, yl), (p.weight("k.lat_up"),))
        p.ins("QMV", (sg, x), (p.weight("k.sh.w_gate"),))
        p.ins("QMV", (su, x), (p.weight("k.sh.w_up"),))
        p.ins("MAP", (sg, sg, su), (vzx.MAP_FN["silu_mul"],))
        p.ins("QMV", (sh, sg), (p.weight("k.sh.w_down"),))
        p.ins("MAP", (out, out, sh), (vzx.MAP_FN["add"],))
        p.ins("END")
        r0 = len(p.insts)
        p.ins("QMV", (ga, xe), (vzx.Program.expert_w(es, 0),))
        p.ins("QMV", (up, xe), (vzx.Program.expert_w(es, 1),))
        p.ins("MAP", (ga, ga, up), (vzx.MAP_FN["silu_mul"],))
        p.ins("QMV", (ye, ga), (vzx.Program.expert_w(es, 2),))
        op, fl, o, _ = p.insts[dsp]
        p.insts[dsp] = (op, fl, o, [es, r0, 4, 0])
        prog = p.save(os.path.join(tmp, "kimi_moe.vzx"))
        m = vz_lib.Model(vzm, mode=vz_lib.MODE_RAM, max_seq=32)
        rt = vz_lib.Runtime(prog, m, max_t=8, max_seq=32)
        T = 7
        xs = r.standard_normal((T, d)).astype(np.float32)
        rt.set_input(x, xs)
        got = rt.run(T=T, pos=0, out_all=True)
        rt.close()
        m.close()
        # independent numpy reference (float64)
        X = xs.astype(np.float64)
        silu = lambda z: z / (1 + np.exp(-z))
        s = 1 / (1 + np.exp(-(X @ W["router"].T.astype(np.float64))))
        ch = s + W["bias"]
        xl_ = X @ W["lat_down"].T
        xln_ = xl_ / np.sqrt((xl_ ** 2).mean(1, keepdims=True) + 1e-5) * W["lat_norm"]
        ref = np.zeros((T, d))
        for t in range(T):
            sel = np.argsort(-ch[t], kind="stable")[:k]
            wsel = s[t, sel] / s[t, sel].sum()
            yl_ = np.zeros(lat)
            for j, e in enumerate(sel):
                h = silu(exp[(e, "w_gate")] @ xln_[t]) * (exp[(e, "w_up")] @ xln_[t])
                yl_ += wsel[j] * (exp[(e, "w_down")] @ h)
            ref[t] = W["lat_up"] @ yl_
        ref += (silu(X @ W["sh_g"].T) * (X @ W["sh_u"].T)) @ W["sh_d"].T
        np.testing.assert_allclose(got, ref, rtol=2e-3, atol=2e-4)


if __name__ == "__main__":
    unittest.main(verbosity=2)
