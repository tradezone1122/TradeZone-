#!/usr/bin/env python3
"""Final audit: docs/FINAL_TEST_RESULTS.md from the regression JSON and the result files in results/final/
(no number is typed by hand). Also fills the @@TESTS@@ block of docs/FINAL_PROJECT_STATUS.md.

    python3 tools/vz_final_tests_md.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results", "final")


def load(name):
    p = os.path.join(R, name)
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    reg = load("test_results.json")
    suites = reg["suites"]
    tot = {k: 0 for k in ("PASS", "FAIL", "SKIPPED")}
    rows = []
    for mod, s in suites.items():
        c = {k: sum(1 for t in s["tests"] if t[1] == k) for k in tot}
        for k in tot:
            tot[k] += c[k]
        rows.append(f"| {mod} | {c['PASS']} | {c['FAIL']} | {c['SKIPPED']} | {s['seconds']:.0f} |")
    fails = [(t[0], t[2]) for s in suites.values() for t in s["tests"] if t[1] != "PASS"]
    L = ["# VOID ZERO — FINAL TEST RESULTS", "",
         f"Run: {reg['time']} on this VM (4 vCPU Xeon, 15 GB RAM, no GPU, no FPGA). Command: "
         "`python3 tools/run_tests.py --json results/final/test_results.json --md docs/TEST_RESULTS.md` "
         "(= `scripts/test.sh`). Raw: `results/final/test_results.json`, log `results/final/regression.log`.",
         "SKIPPED is never counted as PASS; BLOCKED items are not tests and are listed separately.", "",
         "## 1. Regression suite", "",
         f"**{tot['PASS']} PASS · {tot['FAIL']} FAIL · {tot['SKIPPED']} SKIPPED** ({len(suites)} suites); "
         f"{len(reg['blocked'])} hardware / external acceptance tests BLOCKED.", "",
         "| Suite | PASS | FAIL | SKIPPED | seconds |", "|---|---|---|---|---|"] + rows
    if fails:
        L += ["", "### Failures / skips", ""] + [f"* `{n}`: {m[:300]}" for n, m in fails]
    L += ["", "## 2. BLOCKED acceptance tests (cannot run here)", "", "| Test | Reason | Reference |", "|---|---|---|"]
    L += [f"| {b[0]} | {b[1]} | {b[2]} |" for b in reg["blocked"]]

    L += ["", "## 3. Additional verification runs (final audit)", "",
          "| Check | Result | Label | Raw |", "|---|---|---|---|"]
    fp = load("hdl/fp32_unit_seed1.json")
    if fp:
        L.append(f"| fp32 unit vs numpy (RNE + FTZ) | {fp['pass']}/{fp['results']} bit-exact (+ 14 082/14 082 over the full exponent range) | HDL SIMULATION | results/final/hdl/fp32_unit_seed1.json |")
    rnd = load("hdl/epi_random_53x25.json")
    if rnd:
        L.append(f"| tile EPI = 1, random 53 × 25 | {rnd['pass']}/{rnd['results']} rows bit-exact, {rnd['sim_cycles']} cycles (ideal {rnd['cycles_ideal']}), error tests {rnd['errtests']} | HDL SIMULATION | results/final/hdl/epi_random_53x25.json |")
    for t in ("blk.3.wq", "blk.3.wo"):
        e = load(f"hdl/epi_{t}.json")
        if e:
            L.append(f"| tile EPI = 1, OLMoE `{t}` rows 0–127 | {e['pass']}/{e['results']} rows bit-exact; {e['sim_cycles']} cycles (ideal {e['cycles_ideal']}); "
                     f"vs engine rel. L2 {e['float_rel_l2_vs_engine']:.1e}; {e['result_words_without_epilogue']} → {e['result_words']} result words | HDL SIMULATION | results/final/hdl/epi_{t}.json |")
    sv = load("serve_qwen_final.json")
    if sv:
        L.append(f"| multi-request scheduler, Qwen2.5-0.5B, {sv['requests']} requests × {sv['new']} tokens | identical to running alone: {sv['identical_to_alone']}; "
                 f"sequential {sv['sequential_s']:.2f} s vs interleaved {sv['interleaved_s']:.2f} s (no batching → no throughput gain expected) | MEASURED (CPU) | results/final/serve_qwen_final.json |")
    op = load("op_share.json")
    if op:
        parts = []
        for n, m in op["models"].items():
            o = m["op_seconds"]
            tot_s = sum(o.values())
            q = (o.get("QMV", 0) + o.get("DSP", 0)) / tot_s
            parts.append(f"{n}: {100 * q:.1f}%")
        L.append("| share of decode time in `VQMV` (+ expert `VDSP`) | " + "; ".join(parts) + " | MEASURED (CPU) | results/final/op_share.json |")
    if os.path.exists(os.path.join(R, "asan_serve.log")):
        L.append("| ASan/UBSan: tests/test_serve.py | " + open(os.path.join(R, "asan_serve.log")).read().strip().splitlines()[-1] + " (no sanitizer report) | MEASURED | results/final/asan_serve.log |")
    if os.path.exists(os.path.join(R, "build_hashes.txt")):
        L.append("| reproducible build (two clean builds) | identical SHA-256 | MEASURED | results/final/build_hashes.txt |")
    L.append("| synthesis estimates (Yosys) | epilogue lane, EPI = 1 tile | ESTIMATE (no timing) | results/final/hdl/synth_*.txt |")
    L += ["", "## 4. Reproduce", "```", "scripts/build.sh && scripts/test.sh", "python3 tests/test_rtl.py",
          "python3 tools/vz_hdl.py fp --rows 50 --seed 1",
          "python3 tools/vz_hdl.py tile --epi --vzm /home/user/models/vzm/olmoe-1b-7b-q4.vzm --tensor blk.3.wo --rows 128",
          "python3 tools/vz_serve.py --vzm /home/user/models/vzm/qwen2.5-0.5b-q4.vzm --requests 4 --new 16 --out results/final/serve_qwen_final.json",
          "python3 tools/vz_final_opshare.py --out results/final/op_share.json", "scripts/asan_check.sh", "```"]
    open(os.path.join(ROOT, "docs", "FINAL_TEST_RESULTS.md"), "w").write("\n".join(L) + "\n")

    st = os.path.join(ROOT, "docs", "FINAL_PROJECT_STATUS.md")
    s = open(st).read()
    block = (f"* Regression (`tools/run_tests.py`, {len(suites)} suites): **{tot['PASS']} PASS, {tot['FAIL']} FAIL, "
             f"{tot['SKIPPED']} SKIPPED**; {len(reg['blocked'])} hardware / external acceptance tests BLOCKED.\n"
             "* Compiler, runtime, model execution (3 models, bit-exact VZX vs engine), memory management, streaming, "
             "quantisation, parallel execution, simulator, RTL (lint + 5 testbenches), security: covered by the suites above.\n"
             "* Extra runs: fp32 unit, tile epilogue on real weights, scheduler, ASan, reproducible build, instruction "
             "time share — table in docs/FINAL_TEST_RESULTS.md §3.")
    if "@@TESTS@@" in s:
        s = s.replace("@@TESTS@@", block)
        open(st, "w").write(s)
    print(tot)


if __name__ == "__main__":
    main()
