#!/usr/bin/env python3
"""VOID ADAPTIVE COMPUTE in hardware: dynamic task-pull dispatcher rtl/vz_task_pull.sv (HDL-SIM, Verilator; FORMAL,
Yosys k-induction).

Tasks = the routed experts of one REAL Kimi K3.1 layer over every position of the reference run
(results/kimi_k31/gen_paris_q8pack.router.npz), duration = tokens routed to the expert x 64 cycles (ARCH cycle model), issued largest first (LPT).  4 physical units; runs with
all units equal and with one unit 4x slower (congestion).  Checked: every task granted exactly once, in queue order;
no error; makespan of the pull dispatcher vs a static round-robin assignment of the same tasks (computed from the
same durations).  Formal: one-hot grants, grants only to idle requesters / only when a task exists, no queue
over/underflow, conservation (issued + queued == loaded) — proven by k-induction; a mutated design (grant when the
queue is empty) must FAIL the proof (the proof is not vacuous).  Cycles are HDL-SIM; no clock-frequency claim.
"""
import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = 4
ROUTES = os.path.join(ROOT, "results", "kimi_k31", "gen_paris_q8pack.router.npz")
OUT = os.path.join(ROOT, "results", "kimi_k31", "task_pull_hdl.json")


def tasks(layer=1, cyc_per_token=64):
    """routed experts of layer `layer` over every position of the reference run (prefill + decode), duration = tokens
    routed to the expert x cyc_per_token (ARCH cycle model), largest first"""
    z = np.load(ROUTES)
    cnt = {}
    for (l, p), r in zip(z["keys"], z["ids"]):
        if int(l) == layer:
            for e in np.asarray(r).reshape(-1):
                cnt[int(e)] = cnt.get(int(e), 0) + 1
    return sorted((cyc_per_token * c for c in cnt.values()), reverse=True)


def static_makespan(d, slowu, slow):
    load = [0] * P
    for i, x in enumerate(d):
        u = i % P
        load[u] += x * (slow if u == slowu else 1)
    return max(load)


@unittest.skipUnless(shutil.which("verilator"), "verilator not installed")
class TestTaskPull(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix="tpull_")
        r = subprocess.run(["verilator", "--binary", "-j", "4", "-Wno-fatal", "--top-module", "tb_task_pull",
                            "-Mdir", cls.tmp, os.path.join(ROOT, "rtl", "vz_task_pull.sv"),
                            os.path.join(ROOT, "rtl", "tb", "tb_task_pull.sv")], capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout[-3000:] + r.stderr[-3000:])
        cls.D = tasks()
        cls.hex = os.path.join(cls.tmp, "t.hex")
        open(cls.hex, "w").write("".join("%08x\n" % d for d in cls.D))

    def run_tb(self, slowu, slow):
        r = subprocess.run([os.path.join(self.tmp, "Vtb_task_pull"), f"+TASKS={self.hex}", f"+NTASK={len(self.D)}",
                            f"+SLOWU={slowu}", f"+SLOW={slow}"], capture_output=True, text=True, timeout=300)
        ln = r.stdout.split("\n")
        self.assertFalse(any(x.startswith("TIMEOUT") for x in ln))
        end = [x for x in ln if x.startswith("END")]
        self.assertEqual(len(end), 1, r.stdout[-400:])
        m = re.match(r"END (\d+) issued (\d+) err (\d+)", end[0])
        g = [tuple(map(int, x.split()[1:])) for x in ln if x.startswith("G ")]
        return int(m.group(1)), int(m.group(2)), int(m.group(3)), g

    def test_dispatch(self):
        rows = []
        for slowu, slow in ((-1, 1), (0, 4), (2, 4)):
            cyc, issued, err, g = self.run_tb(slowu, slow)
            self.assertEqual(err, 0)
            self.assertEqual(issued, len(self.D))
            self.assertEqual([t for _, t, _ in g], list(range(len(self.D))))      # exactly once, queue order
            per = [sum(1 for u, _, _ in g if u == k) for k in range(P)]
            st = static_makespan(self.D, slowu, slow)
            rows.append(dict(slow_unit=slowu, slow_factor=slow, tasks=len(self.D), pull_cycles=cyc,
                             static_rr_cycles=st, tasks_per_unit=per,
                             lower_bound_cycles=int(np.ceil(sum(self.D) / (P - 1 + 1 / slow))) if slow > 1
                             else int(np.ceil(sum(self.D) / P))))
            if slow == 1:                                                         # handshake overhead, reported
                rows[-1]["pull_minus_static_cycles_per_task"] = round((cyc - st) / len(self.D), 2)
            if slow > 1:
                self.assertLess(cyc, st)                                          # routes around the slow unit
                self.assertEqual(min(per), per[slowu])                            # the slow unit pulls fewest
        json.dump(dict(label="HDL-SIM (Verilator) of rtl/vz_task_pull.sv, 4 units; tasks = routed experts of real "
                             "Kimi K3.1 layer 1 over all reference positions, duration = tokens x 64 cycles (ARCH "
                             "cycle model); "
                             "static_rr_cycles computed from the same durations", rows=rows),
                  open(OUT, "w"), indent=1)


@unittest.skipUnless(shutil.which("yosys"), "yosys not installed")
class TestTaskPullFormal(unittest.TestCase):
    def prove(self, src):
        d = tempfile.mkdtemp(prefix="fvtp_")
        open(os.path.join(d, "vz_task_pull.sv"), "w").write(src)
        ys = open(os.path.join(ROOT, "rtl", "formal", "fv_task_pull.ys")).read().replace("../vz_task_pull.sv",
                                                                                         "vz_task_pull.sv")
        open(os.path.join(d, "fv.ys"), "w").write(ys)
        return subprocess.run(["yosys", "-q", "-s", "fv.ys"], cwd=d, capture_output=True, text=True, timeout=1500)

    def test_proof_and_mutation(self):
        src = open(os.path.join(ROOT, "rtl", "vz_task_pull.sv")).read()
        self.assertEqual(self.prove(src).returncode, 0)
        bad = src.replace("wire grant = pick_v && !empty;", "wire grant = pick_v;")
        self.assertNotEqual(bad, src)
        self.assertNotEqual(self.prove(bad).returncode, 0)                        # the proof catches the bug


if __name__ == "__main__":
    unittest.main()
