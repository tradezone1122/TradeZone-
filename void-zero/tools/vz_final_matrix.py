#!/usr/bin/env python3
"""Final audit feature matrix: one source of truth -> docs/final_feature_matrix.json + docs/FINAL_FEATURE_MATRIX.md.

Statuses (final audit scheme, requested by the owner):
  COMPLETE         implemented and verified (a test or a reproducible run on this machine)
  PARTIAL          implemented but incomplete (the limitation is stated)
  NOT IMPLEMENTED  missing
  BLOCKED          needs hardware or external resources that are not available here (dependency named)
  FAILED           implementation exists but verification failed
Simulation and RTL results are never counted as hardware. No completion percentage is computed.

    python3 tools/vz_final_matrix.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# (area, feature, status, evidence, tests, remaining / dependency)
M = [
    # ---------------------------------------------------------------- language, compiler, ISA, runtime
    ("Software stack", "VOID LANG v0 (+ prefetch_hint)", "COMPLETE",
     "lang/qwen2.void, olmo.void, olmoe.void, expert.void compile (voidc) and run bit-exact vs the engine",
     "test_voidc, test_void_model, test_void_dense, test_void_tiny", "VOID LANG syntax for the v2 ops (programs use the assembler, tools/voidc/vzx.py)"),
    ("Software stack", "VOID compiler (lexer, parser, type/shape checks, codegen)", "COMPLETE",
     "tools/voidc/*.py; 3 model programs compile in 0.08–0.15 s (340 instructions for OLMoE)", "test_voidc", "—"),
    ("Software stack", "VOID IR + passes (fusion, DCE, placement, exactness, liveness / register allocation)", "COMPLETE",
     "tools/voidc/ir.py, passes.py; --emit-ir / --emit-asm", "test_voidc", "no cost-model-driven scheduling"),
    ("Software stack", "VOID ISA v0 (12 opcodes) + v1 (VPF) + v2 (LATT, MLA, SATT, SROUTE) (S4)", "COMPLETE",
     "src/vz_rt.h, src/vz_ops2.c, docs/ISA_SPEC.md, docs/S4_ADVANCED_OPS.md; per-opcode load-time validation; v2 ops vs independent float64 forms",
     "test_void_isa, test_security, test_ops2", "KDA conv1d / gates, DSA over the latent cache (S5 list)"),
    ("Software stack", "End-to-end stack: text → tokenizer → voidc → VZX → runtime → text; HTTP serving", "COMPLETE",
     "Qwen2.5-0.5B Q4 vs PyTorch FP32 top-1 95.8 %; OLMoE Q4-AW vs Q8 engine 93 % (gate ≥ 80 % fixed before running); 2-process cluster over HTTP = single process (results/e2e/)",
     "test_e2e_stack", "built-in tokenizer (uses the HF tokenizer.json)"),
    ("Software stack", "VZX program format (versioning, validation, v0 compatibility)", "COMPLETE",
     "0 crashes on 1200 fuzzed files (phase 17); v1 runtime runs v0 programs", "test_security, test_void_isa", "—"),
    ("Software stack", "VOID runtime — CPU reference backend", "COMPLETE",
     "src/vz_rt.c; whole models through VZX bit-exact vs engine", "test_void_model, test_void_dense", "—"),
    ("Software stack", "VOID runtime — NDP backend (emulated near-data device process)", "PARTIAL",
     "src/vz_ndp*.c: experts in a separate process over U banks, shared memory, fault fallback; EMULATED on the same CPU",
     "test_ndp, test_void_moe", "a real near-memory device"),
    ("Software stack", "Backend registry (capabilities, fallback, never reports hardware it does not have)", "COMPLETE",
     "vz_rt_backend_info; FPGA returns -2 with a reason", "test_void_sim", "—"),
    ("Software stack", "Runtime FPGA backend (VZ_BK_FPGA) (H1.6)", "PARTIAL",
     "src/vz_fpga.c: device API (load/submit/wait/readback), VQMV offload, CPU fallback on error/timeout/loss; runs "
     "ONLY against a MOCK software model of the tile (labelled MOCK, not hardware); Qwen/OLMo/OLMoE greedy tokens "
     "identical, 0 fallbacks after injected faults", "test_fpga_backend",
     "real driver + board (BLOCKED: FPGA board + vendor tools); resident weights"),
    # ---------------------------------------------------------------- compute engine
    ("Compute engine", "Q4G64 / Q8G64 / F32 kernels (AVX-512 VNNI), Exact Mode", "COMPLETE",
     "src/vz_qgemm.c, src/vz_llm.c; PyTorch logit checks (docs/06, 10A)", "test_vz, test_void_tiny", "—"),
    ("Compute engine", "Parallel execution (OpenMP rows, expert-parallel threads, parallel element-wise ops)", "COMPLETE",
     "VZ_EXPERT_PAR, docs/10D; results identical to serial", "test_void_parallel, test_void_moe", "—"),
    ("Compute engine", "AMX-INT8 prefill path (opt-in, approximate) — CPU feature, NOT VOID hardware", "COMPLETE",
     "docs/PHASE16", "test_amx", "—"),
    ("Compute engine", "Multi-sequence batched decoding (several requests in one matmul) (S1)", "COMPLETE",
     "vz_llm_forward_batch: logits bit-identical to each session alone (Qwen, OLMo, OLMoE); 8×32 tokens on this CPU: "
     "batched 87–91 vs sequential 40 tok/s (Qwen), 31 vs 17 (OLMo), 26 vs 19 (OLMoE), results/s1/; ASan clean",
     "test_serve", "batched prefill of several prompts; threads"),
    # ---------------------------------------------------------------- memory
    ("Memory", "Memory planner / adaptive residency / budget engine", "COMPLETE",
     "tools/vz_planner.py, vz_budget*.py, vz_adaptive.py; docs/07, 08", "test_vz, test_void_stream", "—"),
    ("Memory", "Streaming engine (layers from storage, ring buffers, direct I/O)", "COMPLETE",
     "OLMoE 27.7 GB FP32 file on 15 GB RAM; docs/06, 10B", "test_void_stream", "—"),
    ("Memory", "Expert cache (slots, eviction, resize, per-layer partition)", "COMPLETE", "docs/07, 10B", "test_void_stream, test_vz", "—"),
    ("Memory", "Predictive expert prefetch (VPF)", "COMPLETE", "decode +28% (distinct) at 12 slots, docs/PHASE10E",
     "test_void_prefetch", "—"),
    ("Memory", "KV cache (paged, F32 exact / INT8)", "COMPLETE", "docs/PHASE10E", "test_void_kv", "latent (MLA) and recurrent-state caches"),
    ("Memory", "KV sessions: independent sequences on one loaded model (final audit)", "COMPLETE",
     "vz_llm_kv_session_*; pointer swap, inactive pages counted in the memory limit; ASan clean", "test_serve", "—"),
    ("Memory", "Memory limits, pressure handling, integrity checks, recovery", "COMPLETE", "docs/08", "test_vz, test_void_stream", "—"),
    ("Memory", "External SSD support (detect, index, fingerprint, disconnect handling)", "COMPLETE", "docs/10C",
     "test_external", "—"),
    ("Memory", "Storage benchmark safety (never touches user files)", "COMPLETE",
     "free-space margin now explicit in tests; default policy max(1 GiB, 5 %) unchanged and tested", "test_storage_safety", "—"),
    ("Memory", "5 TB physical external SSD acceptance run", "BLOCKED", "procedure ready (docs/10C)", "—", "the physical SSD"),
    ("Memory", "DMA instruction (VDMA) / hardware DMA engine", "PARTIAL", "AXI4 DMA in RTL (H7, formal); no VDMA ISA op yet (roadmap A5)", "test_rtl_engine", "VZX-H DMA op"),
    ("Memory", "Distributed memory across devices / nodes", "PARTIAL", "S6: layer ranges and their KV on separate device processes", "test_cluster", "expert-level distribution"),
    ("Memory", "Latent (MLA) KV cache and recurrent linear-attention state (S4)", "COMPLETE", "docs/S4_ADVANCED_OPS.md", "test_ops2", "—"),
    # ---------------------------------------------------------------- quantisation
    ("Quantisation", "Q4G64, Q8G64, mixed per tensor", "COMPLETE", "tools/vz_import.py", "test_vz, test_void_dense", "—"),
    ("Quantisation", "Error-feedback (GPTQ-style) Q4G64, same format and kernel (S7)", "PARTIAL",
     "OLMoE held-out ppl gap to Q8 = 29.5% of plain Q4's (gate <= 50%: PASS; per file 16-48%); NOT better than "
     "phase-17 AW (27.9%); greedy agreement with Q8 worse than AW (results/s7/gptq_eval.json)", "test_quant_gptq",
     "only OLMoE; AW + error feedback combined not built"),
    ("Quantisation", "Activation-aware Q4G64 (all matrices incl. wo and experts)", "COMPLETE",
     "OLMoE held-out ppl gap to Q8 +1.3…3.6% (was +5.1…10.6%), better than llama.cpp q4_0", "test_quant_awq",
     "measured on OLMoE only"),
    ("Quantisation", "MXFP4 (OCP MX: FP4 E2M1 + E8M0 per 32) weights (S3)", "PARTIAL",
     "VZ_DT_MXFP4 in loader / kernel / runtime / VOID LANG; dequantisation bit-exact vs numpy for all 16 codes × 256 "
     "scales; tiny model == F32 model of the same weights (rel 2.8e-7); kernel 1.25–1.4× slower than Q4G64 on this CPU "
     "(results/s3/kernel_speed.json); rel RMS error 0.109 vs Q4G64 0.083 on random weights", "test_mxfp4",
     "not verified on a real MXFP4 checkpoint (none available); no MXFP4 RTL lane; embedding / head stay Q8"),
    ("Quantisation", "FP8 / NF4 formats", "NOT IMPLEMENTED", "—", "—", "—"),
    # ---------------------------------------------------------------- NDP architecture & hardware
    ("Architecture", "NDP architecture (near-data expert execution)", "PARTIAL",
     "software emulation (device process, banks); architecture spec docs/15, PHASE11", "test_ndp", "real hardware"),
    ("Architecture", "Cycle-aware hardware simulator (+ expert-parallel model, S2)", "PARTIAL",
     "vs measured CPU on this host: OLMoE −3.2 % (gate ≤ 15 %), OLMo +2 %, Qwen +17 % (docs/S2_EXPERT_PARALLEL_SIM.md)", "test_void_sim",
     "calibration against real VOID/FPGA hardware (BLOCKED, workflow ready: H1.7)"),
    ("Architecture", "Architecture review for ASIC scalability (12 questions)", "COMPLETE",
     "docs/ARCHITECTURE_REVIEW.md: 3 defects fixed, 8 open items A1–A8 in the roadmap", "—", "A1–A8"),
    ("RTL", "QMV lane (multiplier-free Q4 × int8)", "COMPLETE", "bit-exact incl. extremes; lint clean", "test_rtl",
     "HDL simulation only"),
    ("RTL", "Compute tile (4 lanes, conflict-free banks, decoder/FSM, 7 error codes, counters)", "COMPLETE",
     "bit-exact on real OLMoE wq/wo, 1027 cycles for 1024 ideal; 10/10 error tests", "test_rtl", "HDL simulation only"),
    ("RTL", "On-tile fp32 epilogue (scales, mins, group reduction → one value per row) (final audit)", "COMPLETE",
     "bit-exact vs the specified order on random data and real OLMoE wq/wo (128/128 rows); vs engine rel. L2 1.8e-7 / 4.3e-7; 32× fewer result words",
     "test_rtl", "—"),
    ("RTL", "Pipelined fp32 epilogue EPI = 2 (3-stage adder, row interleave, stall) (H1.1)", "COMPLETE",
     "bit-exact on real OLMoE wq/wo (128/128) incl. 25% stall + mid-run reset; 19 124 adder vectors; longest register "
     "path 32 cells vs 124 (Yosys, logic depth only)", "test_rtl", "timing only after P&R (BLOCKED)"),
    ("RTL", "Board wrapper vz_axi_tile (AXI4-Lite registers, AXI4-Stream load/result, irq) (H1.3)", "COMPLETE",
     "simulation with load gaps, result backpressure, HOLD, errors, W1C, reset: 23–24/24 checks + results bit-exact",
     "test_rtl", "board top (PLL, PCIe DMA IP) needs the chosen board"),
    ("RTL", "FPGA flow templates (constraints, Vivado / Quartus scripts) (H1.5)", "PARTIAL",
     "fpga/: templates checked for consistency, never run", "test_fpga_flow", "vendor tools + board (BLOCKED)"),
    ("RTL", "IEEE fp32 mul/add (RNE, flush-to-zero), f16→f32, int→f32", "COMPLETE",
     "14 060 + 14 082 vectors bit-exact vs numpy (normal and full exponent range)", "test_rtl", "—"),
    ("RTL", "Ring NoC + network interface + 4-tile cluster", "COMPLETE",
     "bit-exact through the NoC on OLMoE expert 12 w_up / w_down", "test_rtl", "mesh NoC; multiple host ports"),
    ("RTL", "Epilogue in the cluster path (NoC metadata packets 7/8) (H1.2)", "COMPLETE",
     "cluster EPI = 2 on OLMoE exp.12 w_down: 96/96 bit-exact, 96 result packets instead of 1 536", "test_rtl",
     "metadata costs one flit per (row, group): pack it"),
    ("RTL", "On-chip memory banks (SRAM, row-striped, conflict-free)", "COMPLETE", "inside the tile", "test_rtl", "—"),
    ("RTL", "AXI4 DMA engine (H7)", "COMPLETE", "random-latency slave, 0 violations; AXI properties PROVEN (any slave)", "test_rtl_engine", "32-bit, 1 burst outstanding (A4)"),
    ("RTL", "External memory controller (HBM / DDR)", "NOT IMPLEMENTED", "vendor IP", "—", "B1 / B7"),
    ("RTL", "Q8 lane and FP32 lane (H2)", "COMPLETE", "Q8 exact incl. 100 real OLMoE groups (formal per element); FP32 bit-exact on real router rows", "test_rtl_engine", "FP32 lane synthesis FAILED (Yosys out of memory)"),
    ("RTL", "Vector unit VPU (16 microcoded fp32 ops) (H3)", "COMPLETE", "bit-exact; exp 0.74 / rsqrt 1.29 / recip 1.23 ulp", "test_rtl_engine", "scalar (A1); RoPE not yet"),
    ("RTL", "Attention engine (H4) and MoE routing / combine engine (H5)", "COMPLETE", "bit-exact; Kimi geometry 896/16 routing", "test_rtl_engine", "performance: A2, A3"),
    ("RTL", "VZX-H sequencer + VZX → VZX-H translation (H6)", "PARTIAL", "programs bit-exact; real VZX programs vs C runtime rel 1.1e-7", "test_rtl_engine", "no QMV / DMA ops, 16-bit addresses (A5)"),
    ("RTL", "2-D mesh NoC (H8)", "COMPLETE", "2×2..4×4 traffic exactly-once and in order; 6 router positions PROVEN; 5.3 k cells", "test_rtl_engine", "virtual channels (A6)"),
    ("RTL", "Formal verification (H9)", "PARTIAL", "mesh ×6, DMA AXI, Q4 / Q8 lanes per element PROVEN (results/h9/)", "rtl/formal/run_formal.sh", "VPU / engine not formal"),
    ("RTL", "Synthesis resource estimates (Yosys, no timing)", "COMPLETE",
     "results/phase17/hdl/synth_*.txt, results/final/hdl/", "—", "vendor-tool utilisation and timing (BLOCKED)"),
    ("Hardware", "FPGA implementation (place & route, timing closure, board run)", "BLOCKED", "board data UNVERIFIED",
     "—", "FPGA board + vendor tools"),
    ("Hardware", "Physical VOID processor (silicon)", "NOT IMPLEMENTED", "architecture + RTL prototype only", "—",
     "full design, verification, PDK, tape-out, funding"),
    # ---------------------------------------------------------------- models
    ("Models", "Qwen2.5-0.5B, OLMo-1B-0724, OLMoE-1B-7B-0924 (engine + VOID LANG)", "COMPLETE",
     "PyTorch reference checks; VOID LANG bit-exact vs engine", "test_vz, test_void_model, test_void_dense", "—"),
    ("Models", "Kimi K3.1 Pro — adapter (metadata level) (S5)", "PARTIAL",
     "real config / index (497 172 tensors, 0 missing) / 4 shard headers (10 835 tensors, 0 mismatches); MXFP4 repack bit-exact vs independent packer; Kimi-shaped MoE block in VZX v2 vs numpy",
     "test_kimi_adapter", "KDA conv1d / gates, DSA over latent cache, situ, attn-res, full program"),
    ("Models", "Kimi K3.1 Pro — execution", "BLOCKED", "not converted, not run (1 560 GB)", "—", "checkpoint (B3) + ≥ 1.6 TB storage (B6)"),
    ("Models", "Other architectures (Llama, Mistral, DeepSeek, …), multimodal encoders, built-in tokenizer",
     "NOT IMPLEMENTED", "—", "—", "adapters + VOID LANG programs"),
    # ---------------------------------------------------------------- scalability / serving
    ("Scalability", "Concurrent inference on one model (time-sliced, KV sessions)", "PARTIAL",
     "tools/vz_serve.py: interleaved and batched (S1) modes, both identical to running alone; batched mode measured "
     "faster than sequential (results/s1/)", "test_serve", "threads; batched prefill"),
    ("Scalability", "Request scheduling + admission control (round robin, queue, context limit)", "PARTIAL",
     "tools/vz_serve.py", "test_serve", "priorities, deadlines, preemption"),
    ("Scalability", "Fault tolerance (device failure → CPU fallback, read retries, checksums)", "PARTIAL",
     "NDP fault injection / killed device; storage disconnect", "test_ndp, test_external, test_void_stream",
     "multi-node failover"),
    ("Scalability", "Multi-device execution / model distribution across devices (S6)", "PARTIAL",
     "layer placement over CPU device processes (TCP); real Qwen in 3 processes bit-identical; failure + KV-replay recovery",
     "test_cluster", "devices are CPU processes, not VOID hardware; expert-level placement"),
    ("Scalability", "Load balancing across devices / servers", "PARTIAL", "placement balanced by per-layer weight bytes (S6)", "test_cluster", "runtime rebalancing"),
    ("Scalability", "Multi-user service (network API, authentication, isolation, quotas)", "PARTIAL",
     "HTTP JSON frontend with input bounds, health, metrics (S6)", "test_cluster, test_e2e_stack", "authentication, quotas, concurrent requests"),
    # ---------------------------------------------------------------- engineering
    ("Engineering", "Build system (Makefile, scripts/build.sh, clean clone, 0 warnings, bit-identical rebuilds)", "COMPLETE",
     "two clean builds give identical SHA-256", "scripts/build.sh", "-march=native: binaries are machine-specific"),
    ("Engineering", "Security audit (malformed files, invalid instructions, API bounds, ASan/UBSan)", "COMPLETE",
     "docs/SECURITY_AUDIT.md; ASan/UBSan of the synthetic, security, serve, FPGA, MXFP4, threads suites clean",
     "test_security", "—"),
    ("Engineering", "ThreadSanitizer audit of explicit threads (S8)", "PARTIAL",
     "found and fixed a data race on statistics shared by I/O / prefetch workers; 0 races on 5 suites (results/s8/); "
     "retry: test_cluster 7/7, 0 races (results/s8/retry/)",
     "test_threads_tiny", "real-model stream/prefetch suites killed by memory under TSan again on retry (needs >= 64 GB host); OpenMP regions not "
     "covered (libgomp not instrumented)"),
    ("Engineering", "Coverage-guided fuzzing of the VZM / VZX loaders (libFuzzer + ASan/UBSan) (S8)", "COMPLETE",
     "10⁶ executions per loader, 0 crashes after fixing 3 VZX runtime defects the fuzzer found (input-register "
     "over-read, unbounded register memory, ATT layer out of bounds); cases kept in results/s8/fuzz_cases",
     "test_security", "fuzz the instruction execution paths with real model weights"),
    ("Engineering", "Benchmark reproducibility protocol", "COMPLETE", "tools/vz_repro.py, docs/PHASE14", "test_void_sim", "—"),
    ("Engineering", "Unified fair benchmark framework (11 metrics, labels, comparison guard)", "COMPLETE",
     "tools/vz_bench.py; CPU MEASURED, simulator SIMULATED, FPGA / NVIDIA / energy BLOCKED with reasons", "test_bench", "hardware backends (B1, B4, B5)"),
    ("Engineering", "Regression suite (tools/run_tests.py)", "COMPLETE", "docs/FINAL_TEST_RESULTS.md", "all", "—"),
    ("Engineering", "Documentation set", "COMPLETE", "docs/", "—", "—"),
    # ---------------------------------------------------------------- evaluation & objectives
    ("Evaluation", "Comparison with NVIDIA GPUs", "BLOCKED", "harness preflight ready (docs/PHASE13)", "test_nvidia_harness",
     "a machine with an NVIDIA GPU (owner: no GPU purchase)"),
    ("Evaluation", "Energy per token", "BLOCKED", "no energy counters in this VM; no RTL power model", "—", "hardware / power tools"),
    ("Objective", "Run complete AI models on VOID hardware without NVIDIA GPUs", "BLOCKED",
     "complete models run on the VOID software stack on a CPU; matrix path verified in RTL simulation", "—",
     "VOID hardware (FPGA first)"),
    ("Objective", "Compete with / outperform NVIDIA", "BLOCKED", "no measurement possible; no claim made", "—",
     "VOID hardware + NVIDIA measurement"),
]

STATUSES = ["COMPLETE", "PARTIAL", "NOT IMPLEMENTED", "BLOCKED", "FAILED"]


def main():
    items = [dict(area=a, feature=f, status=s, evidence=e, tests=t, remaining=r) for a, f, s, e, t, r in M]
    for it in items:
        assert it["status"] in STATUSES, it
    counts = {s: sum(1 for i in items if i["status"] == s) for s in STATUSES}
    out = dict(generated="final audit", statuses=STATUSES,
               rule="no completion percentage; BLOCKED is never counted as COMPLETE; simulation is never hardware",
               items=items, status_counts=counts)
    json.dump(out, open(os.path.join(ROOT, "docs", "final_feature_matrix.json"), "w"), indent=1, ensure_ascii=False)
    L = ["# VOID ZERO — FINAL FEATURE MATRIX", "",
         "Generated by `tools/vz_final_matrix.py` (machine-readable copy: `docs/final_feature_matrix.json`).",
         "Statuses: **COMPLETE** implemented and verified · **PARTIAL** implemented but incomplete · **NOT IMPLEMENTED** "
         "missing · **BLOCKED** needs unavailable hardware / external resources · **FAILED** implementation exists but "
         "verification failed. RTL results are HDL simulation, never hardware. No completion percentage is computed.", "",
         "Counts: " + " · ".join(f"{s} {counts[s]}" for s in STATUSES), ""]
    area = None
    for it in items:
        if it["area"] != area:
            area = it["area"]
            L += ["", f"## {area}", "", "| Feature | Status | Evidence | Tests | Remaining / dependency |", "|---|---|---|---|---|"]
        L.append(f"| {it['feature']} | **{it['status']}** | {it['evidence']} | {it['tests']} | {it['remaining']} |")
    open(os.path.join(ROOT, "docs", "FINAL_FEATURE_MATRIX.md"), "w").write("\n".join(L) + "\n")
    print(counts)


if __name__ == "__main__":
    main()
