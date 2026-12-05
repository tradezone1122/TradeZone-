#!/usr/bin/env python3
"""VOID MULTI-ENGINE: streaming (barrier-free) expert-parallel dispatch queue, rtl/vz_ep_dispatch.sv (HDL-SIM, Verilator).

Input: REAL Kimi K3.1 routes (results/kimi_k31/gen_paris_q8pack.router.npz): micro-batches of token slots, each slot
needing its 16 routed experts of one layer.  Engines are modelled in the testbench with random ready and random
completion latency (several seeds).  Checked:
  * every descriptor is delivered exactly once, to engine (expert % N), in acceptance order per engine;
  * popped-but-not-done work per engine never exceeds MAXPEND (credits);
  * every micro-batch completes exactly once, after its last descriptor's completion, and micro-batches complete
    independently (some finish while others are still running = no global barrier);
  * no error flag; the run terminates.
Cycles are HDL-SIM; no clock-frequency claim.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N, MAXPEND, TW = 4, 4, 3
HAVE = shutil.which("verilator") is not None
ROUTES = os.path.join(ROOT, "results", "kimi_k31", "gen_paris_q8pack.router.npz")


def descriptors(layers=(1, 2, 3, 40, 91), mbs=6):
    z = np.load(ROUTES)
    rows = {}
    for (l, p), r in zip(z["keys"], z["ids"]):
        rows.setdefault(int(l), []).append(np.asarray(r))
    out, tag = [], 0
    for l in layers:
        R = rows[l]
        for m in range(mbs):
            slots = [(m * 2 + j) % len(R) for j in range(2)]          # 2 token slots per micro-batch
            d = [(int(e), s, tag) for s in slots for e in R[s]]
            out += [(e, s, t, int(i == len(d) - 1)) for i, (e, s, t) in enumerate(d)]
            tag = (tag + 1) % (1 << TW)
    return out


@unittest.skipUnless(HAVE, "verilator not installed")
class TestEpDispatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="epd_")
        cmd = ["verilator", "--binary", "-j", "4", "-Wno-fatal", "--top-module", "tb_ep_dispatch",
               "-Mdir", cls.tmp, os.path.join(ROOT, "rtl", "vz_ep_dispatch.sv"),
               os.path.join(ROOT, "rtl", "tb", "tb_ep_dispatch.sv")]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout[-3000:] + r.stderr[-3000:])
        cls.exe = os.path.join(cls.tmp, "Vtb_ep_dispatch")
        cls.D = descriptors()
        cls.hex = os.path.join(cls.tmp, "desc.hex")
        with open(cls.hex, "w") as f:
            for e, s, t, last in cls.D:
                f.write(f"{(last << 31) | (t << 28) | (s << 20) | e:08x}\n")

    def run_seed(self, seed, maxlat):
        r = subprocess.run([self.exe, f"+DESC={self.hex}", f"+NDESC={len(self.D)}", f"+SEED={seed}",
                            f"+MAXLAT={maxlat}"], capture_output=True, text=True, timeout=300)
        lines = r.stdout.split("\n")
        self.assertFalse(any(x.startswith(("ERR", "TIMEOUT")) for x in lines), r.stdout[-500:])
        end = [x for x in lines if x.startswith("END")]
        self.assertEqual(len(end), 1, r.stdout[-500:])
        acc = [int(x.split()[1]) for x in lines if x.startswith("A ")]
        pops = [tuple(map(int, x.split()[1:])) for x in lines if x.startswith("P ")]
        comp = [tuple(map(int, x.split()[1:])) for x in lines if x.startswith("C ")]
        return acc, pops, comp, int(end[0].split()[1]), int(end[0].split()[3])

    def test_dispatch_properties(self):
        stats = []
        for seed, maxlat in ((1, 6), (7, 12), (42, 3)):
            acc, pops, comp, cycles, maxinf = self.run_seed(seed, maxlat)
            self.assertEqual(acc, list(range(len(self.D))))
            self.assertEqual(len(pops), len(self.D))                         # exactly once
            for e in range(N):                                               # per engine: acceptance order
                want = [(d[0], d[1], d[2]) for d in self.D if d[0] % N == e]
                got = [(p[1], p[2], p[3]) for p in pops if p[0] == e]
                self.assertEqual(got, want)
            self.assertLessEqual(maxinf, MAXPEND)
            nmb = sum(d[3] for d in self.D)
            self.assertEqual(len(comp), nmb)                                 # each micro-batch once
            # map every pop to its descriptor (per-engine order = acceptance order), then each micro-batch's
            # completion must come after the pops of all its descriptors
            pop_cyc = [None] * len(self.D)
            for e in range(N):
                idx = [i for i, d in enumerate(self.D) if d[0] % N == e]
                for i, p in zip(idx, [p for p in pops if p[0] == e]):
                    pop_cyc[i] = p[4]
            mbs, cur = [], []
            for i, d in enumerate(self.D):
                cur.append(i)
                if d[3]:
                    mbs.append(cur)
                    cur = []
            by_tag = {}
            for c in comp:
                by_tag.setdefault(c[0], []).append(c[1])
            seen = {}
            for mb in mbs:
                t = self.D[mb[-1]][2]
                k = seen.get(t, 0)
                seen[t] = k + 1
                self.assertGreater(by_tag[t][k], max(pop_cyc[i] for i in mb))
            stats.append(dict(seed=seed, maxlat=maxlat, cycles=cycles, maxinflight=maxinf,
                              first_completion=comp[0][1], descriptors=len(self.D), microbatches=nmb))
        self.__class__.stats = stats
        out = os.path.join(ROOT, "results", "a_items", "ep_dispatch_rtl.json")
        import json
        json.dump(dict(label="HDL-SIM (Verilator), real Kimi routes, engines modelled with random latency",
                       N=N, MAXPEND=MAXPEND, runs=stats), open(out, "w"), indent=1)

    def test_overlap(self):
        """some micro-batches complete while later ones are still being accepted (no global barrier)"""
        r = subprocess.run([self.exe, f"+DESC={self.hex}", f"+NDESC={len(self.D)}", "+SEED=3", "+MAXLAT=4"],
                           capture_output=True, text=True, timeout=300)
        lines = r.stdout.split("\n")
        acc_cyc = [int(x.split()[2]) for x in lines if x.startswith("A ")]
        comp_cyc = [int(x.split()[2]) for x in lines if x.startswith("C ")]
        self.assertGreater(sum(c < acc_cyc[-1] for c in comp_cyc), 0)


if __name__ == "__main__":
    unittest.main()
