#!/usr/bin/env python3
"""Run every tests/test_*.py and classify each test: PASS / FAIL / SKIPPED (errors count as FAIL).
Hardware acceptance tests that cannot exist on this machine are listed as BLOCKED (they are not unit tests).
SKIPPED is never counted as PASS.

    python3 tools/run_tests.py --json results/phase15/test_results.json --md docs/TEST_RESULTS.md
"""
import argparse
import glob
import json
import os
import signal
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRIVER = r'''
import json, sys, unittest, os
sys.path.insert(0, os.path.join(sys.argv[2], "tests")); sys.path.insert(0, os.path.join(sys.argv[2], "tools"))
os.chdir(sys.argv[2])
res = []
class R(unittest.TextTestResult):
    def addSuccess(self, t): super().addSuccess(t); res.append((t.id(), "PASS", ""))
    def addFailure(self, t, e): super().addFailure(t, e); res.append((t.id(), "FAIL", self._exc_info_to_string(e, t)[-600:]))
    def addError(self, t, e): super().addError(t, e); res.append((str(t), "FAIL", self._exc_info_to_string(e, t)[-600:]))
    def addSkip(self, t, r): super().addSkip(t, r); res.append((t.id(), "SKIPPED", str(r)))
    def addSubTest(self, t, s, e):
        super().addSubTest(t, s, e)
        if e is not None: res.append((s.id(), "FAIL", self._exc_info_to_string(e, t)[-600:]))
suite = unittest.defaultTestLoader.loadTestsFromName(sys.argv[1])
unittest.TextTestRunner(resultclass=R, verbosity=0, stream=open(os.devnull, "w")).run(suite)
print("@@RESULTS@@" + json.dumps(res))
'''
BLOCKED = [
    ("Real external SSD (~5 TB) acceptance test", "no physical external SSD attached", "docs/10C"),
    ("FPGA backend (VZ_BK_FPGA) on a REAL board (test_fpga_backend against hardware, measured cycles/row, H1.7)",
     "no FPGA board / driver; only the MOCK software model runs here", "docs/H1_BOARD_REQUIREMENTS.md"),
    ("NVIDIA GPU benchmark (llama.cpp CUDA)", "no NVIDIA GPU/driver/CUDA", "docs/PHASE13"),
    ("VOID hardware vs NVIDIA comparison", "no VOID hardware", "docs/14"),
    ("Energy per token (RAPL / board sensors)", "no energy counters exposed in this VM", "docs/PHASE14"),
    ("RTL on an FPGA: place & route, timing closure, on-board run", "no FPGA board, no vendor tools", "docs/HARDWARE_DESIGN.md"),
    ("Kimi K3.1 Pro: a local copy of the checkpoint and a regression-time run (the whole model DID run on CPU with real "
     "weights streamed by HTTP range reads: 2574 s for the first token, 849-947 s per decode token; results/kimi_k31/, "
     "not part of this suite run)",
     "checkpoint (1,560 GB) not stored here (no >=1.6 TB storage); streaming needs the network",
     "docs/VOID_ZERO_KIMI_K3_1_EXECUTION_REPORT.md"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True)
    ap.add_argument("--md")
    ap.add_argument("--suite-timeout", type=int, default=2400, help="seconds per suite; exceeded = FAIL (TIMEOUT)")
    ap.add_argument("--suites", nargs="*", help="run only these suites (module names, e.g. test_rtl_engine); default all")
    a = ap.parse_args()
    out = dict(time=time.strftime("%Y-%m-%dT%H:%M:%S"), suites={}, blocked=BLOCKED)
    for f in sorted(glob.glob(os.path.join(ROOT, "tests", "test_*.py"))):
        mod = os.path.basename(f)[:-3]
        if a.suites and mod not in a.suites:
            continue
        t0 = time.time()
        # A hung suite (e.g. a simulator stuck in delta cycles) is killed with its children and counted as FAIL
        # (TIMEOUT), never skipped: before this limit existed one hang blocked the whole regression silently.
        pr = subprocess.Popen([sys.executable, "-W", "ignore", "-c", DRIVER, mod, ROOT], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True, start_new_session=True)
        try:
            so, se = pr.communicate(timeout=a.suite_timeout)
            line = next((l for l in so.splitlines() if l.startswith("@@RESULTS@@")), None)
            tests = json.loads(line[len("@@RESULTS@@"):]) if line else [(mod, "FAIL", "suite crashed: " + se[-600:])]
        except subprocess.TimeoutExpired:
            os.killpg(pr.pid, signal.SIGKILL)
            pr.communicate()
            tests = [(mod, "FAIL", f"TIMEOUT: suite exceeded {a.suite_timeout} s and was killed")]
        out["suites"][mod] = dict(seconds=time.time() - t0, tests=tests)
        c = {k: sum(1 for t in tests if t[1] == k) for k in ("PASS", "FAIL", "SKIPPED")}
        print(f"{mod:24s} PASS {c['PASS']:3d}  FAIL {c['FAIL']:2d}  SKIPPED {c['SKIPPED']:2d}  ({time.time() - t0:.0f}s)", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
    json.dump(out, open(a.json, "w"), indent=1)
    if a.md:
        tot = {k: 0 for k in ("PASS", "FAIL", "SKIPPED")}
        rows = []
        for mod, s in out["suites"].items():
            c = {k: sum(1 for t in s["tests"] if t[1] == k) for k in tot}
            for k in tot:
                tot[k] += c[k]
            rows.append(f"| {mod} | {c['PASS']} | {c['FAIL']} | {c['SKIPPED']} | {s['seconds']:.0f} s |")
        bad = [f"- **{t[1]}** `{t[0]}`: {t[2][:200]}" for s in out["suites"].values() for t in s["tests"] if t[1] != "PASS"]
        md = [f"# TEST RESULTS ({out['time']})", "",
              "Produced by `python3 tools/run_tests.py`. Errors are counted as FAIL; SKIPPED is never counted as PASS.", "",
              "| Suite | PASS | FAIL | SKIPPED | Time |", "|---|---|---|---|---|", *rows,
              f"| **Total** | **{tot['PASS']}** | **{tot['FAIL']}** | **{tot['SKIPPED']}** | |", "",
              "## Not PASS", *(bad or ["- none"]), "",
              "## BLOCKED (acceptance tests that need hardware absent from this machine)",
              "| Test | Why blocked | Doc |", "|---|---|---|", *[f"| {t} | {w} | {d} |" for t, w, d in BLOCKED], "",
              "Synthetic fixtures (`tests/test_void_tiny.py`, fake `nvidia-smi` in `tests/test_nvidia_harness.py`) test the "
              "software in isolation; they never replace the full-model or hardware acceptance tests.",
              "`tests/test_external.py` needs root and loop devices (simulated volume)."]
        open(a.md, "w").write("\n".join(md) + "\n")


if __name__ == "__main__":
    main()
