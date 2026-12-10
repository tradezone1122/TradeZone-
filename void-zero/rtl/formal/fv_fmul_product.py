#!/usr/bin/env python3
"""F8 lemma A (z3, integer arithmetic): the two partial products of rtl/vz_fmul_pipe.sv add up to the full 24 x 24-bit
significand product, and no register width overflows - so the bit-vector values equal the integer values.

  ma = {1, a[22:0]}  in [2^23, 2^24)      L = b[11:0]       in [0, 2^12)      H = {1, b[22:12]} in [2^11, 2^12)
  pl1 = ma * L  (36-bit register)         ph1 = ma * H (36-bit register)      p2 = ph1 * 2^12 + pl1 (48-bit register)
  claims: pl1 < 2^36, ph1 < 2^36, p2 < 2^48 (no truncation anywhere), p2 == ma * (H * 2^12 + L) == ma * mb.
A direct bit-level proof (Yosys sat, z3 via smtbmc) timed out after 300 s: kept in formal_fp32_fmul_product_bitlevel.txt.
"""
import sys
import z3

ma, L, H = z3.Ints("ma L H")
dom = [ma >= 2 ** 23, ma < 2 ** 24, L >= 0, L < 2 ** 12, H >= 2 ** 11, H < 2 ** 12]
mb = H * 2 ** 12 + L
claims = {"pl1 < 2^36": ma * L < 2 ** 36, "ph1 < 2^36": ma * H < 2 ** 36,
          "p2 < 2^48": ma * H * 2 ** 12 + ma * L < 2 ** 48,
          "p2 == ma * mb": ma * H * 2 ** 12 + ma * L == ma * mb,
          "mb == {1, b[22:0]} in [2^23, 2^24)": z3.And(mb >= 2 ** 23, mb < 2 ** 24)}
ok = True
for name, c in claims.items():
    s = z3.Solver()
    s.set("timeout", 600000)
    s.add(dom + [z3.Not(c)])
    r = s.check()
    print(f"{name}: {'PROVEN' if r == z3.unsat else r}")
    ok &= (r == z3.unsat)
# the check can fail: a 35-bit register would truncate
s = z3.Solver()
s.add(dom + [z3.Not(ma * H < 2 ** 35)])
print("mutation (35-bit register): " + ("caught (counterexample exists)" if s.check() == z3.sat else "NOT caught"))
sys.exit(0 if ok else 1)
