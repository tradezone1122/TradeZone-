#!/usr/bin/env python3
"""Benchmark framework rules (tools/vz_bench.py): the comparison guard, labels, and metrics that must be BLOCKED rather
than estimated. These tests use synthetic records; they check the RULES, not performance.

    python3 tests/test_bench.py
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import vz_bench as B  # noqa: E402

CPU = dict(backend="cpu", label="MEASURED: VOID runtime on this machine's CPU — not VOID hardware", vzm="a.vzm")


class TestBenchRules(unittest.TestCase):
    def test_metric_schema(self):
        self.assertEqual(len(B.METRICS), 11)
        for m in ("tokens_per_s", "ttft_s", "inter_token_latency_s", "joules_per_token", "perf_per_watt",
                  "model_accuracy_ppl", "scaling_efficiency", "memory_bandwidth_GBps"):
            self.assertIn(m, B.METRICS)

    def test_cpu_vs_cpu_same_model_is_comparable_but_says_nothing_about_hardware(self):
        c = B.comparable(CPU, dict(CPU))
        self.assertTrue(c["performance"])
        self.assertFalse(c["void_hardware_claim"])

    def test_cpu_vs_nvidia_never_supports_a_void_hardware_claim(self):
        gpu = dict(backend="nvidia", label="MEASURED: llama.cpp CUDA", vzm="a.vzm")
        c = B.comparable(CPU, gpu)
        self.assertFalse(c["void_hardware_claim"])
        self.assertTrue(any("VOID hardware" in r for r in c["reasons"]))

    def test_simulated_or_blocked_not_comparable(self):
        sim = dict(backend="sim", label="SIMULATED — not measured hardware", vzm="a.vzm")
        self.assertFalse(B.comparable(CPU, sim)["performance"])
        blk = dict(backend="fpga", label="BLOCKED", vzm="a.vzm")
        c = B.comparable(blk, dict(CPU))
        self.assertFalse(c["performance"])
        self.assertFalse(c["void_hardware_claim"])

    def test_different_precision_needs_accuracy(self):
        c = B.comparable(CPU, dict(CPU, vzm="b.vzm"))
        self.assertFalse(c["performance"])

    def test_asic_never_measured(self):
        asic = dict(backend="asic", label="MEASURED (claimed)", vzm="a.vzm")
        self.assertFalse(B.comparable(asic, dict(CPU))["void_hardware_claim"])

    def test_measured_fpga_allows_hardware_statement(self):
        f = dict(backend="fpga", label="MEASURED: board X", vzm="a.vzm")
        self.assertTrue(B.comparable(f, dict(CPU))["void_hardware_claim"])

    def test_energy_blocked_without_counter_never_estimated(self):
        w = dict(runs=[dict(ttft_s=0.1, step_s=[0.05, 0.05], wall_s=0.2, bytes_per_token=0.0, energy_j=None)] * 3,
                 ppl=10.0, vmhwm_kb=1000000, weight_file_bytes=1)
        s = B.summarize(w, 2)
        for k in ("power_w", "joules_per_token", "perf_per_watt"):
            self.assertEqual(s[k]["status"], "BLOCKED")
        self.assertEqual(s["memory_bandwidth_GBps"]["status"], "NOT_REPORTED")
        self.assertAlmostEqual(s["tokens_per_s"]["median"], 20.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
