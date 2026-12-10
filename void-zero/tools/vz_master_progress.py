#!/usr/bin/env python3
"""VOID ZERO — unified progress (VOID_ZERO_MASTER_PROGRESS.md) from a FIXED item list with a FIXED scoring rule.

Scoring rule (fixed; do not change it to move a percentage):
  * every item of an area weighs the same; DONE = 1, PARTIAL = 0.5, NOT DONE = 0, BLOCKED (hardware / tool / PDK) = 0;
  * an item may only be DONE / PARTIAL if every evidence path it cites exists in the repository (checked here; a
    missing path turns the item into "EVIDENCE MISSING" = 0);
  * development completion (software, architecture, RTL, formal, tests) and hardware readiness (FPGA, ASIC) are
    separate tables; hardware readiness additionally shows the share of items that are BLOCKED by absent hardware,
    and never counts them as done.
Items are added (never removed) when the scope grows; a removed item would raise percentages without work.
    python3 tools/vz_master_progress.py [regression.json] > VOID_ZERO_MASTER_PROGRESS.md
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCORE = {"DONE": 1.0, "PARTIAL": 0.5, "NOT DONE": 0.0, "BLOCKED": 0.0}

# (area, id, item, status, evidence paths, note)
ITEMS = [
    # ------------------------------------------------------------------ software
    ("software", "S1", "VOID LANG front-end, IR, passes, codegen (voidc -> VZX)", "DONE",
     ["tests/test_voidc.py", "tests/test_void_model.py"], "OLMoE / OLMo / Qwen programs"),
    ("software", "S2", "VOID ISA / VZX runtime on CPU (C kernels)", "DONE", ["tests/test_void_isa.py", "tests/test_vz.py"], ""),
    ("software", "S3", "Quantisation on CPU: Q4 / Q8 / AWQ / GPTQ / MXFP4", "DONE",
     ["tests/test_quant_awq.py", "tests/test_quant_gptq.py", "tests/test_mxfp4.py"], ""),
    ("software", "S4", "Storage streaming, residency, prefetch, KV cache", "DONE",
     ["tests/test_void_stream.py", "tests/test_void_prefetch.py", "tests/test_void_kv.py"], ""),
    ("software", "S5", "External SSD support (software; simulated volume) + Kimi SSD mirror (resume, no re-download)", "DONE",
     ["tests/test_external.py", "tests/test_kimi_hub_cache.py"], "acceptance on a real 5 TB SSD is item H-SSD (BLOCKED)"),
    ("software", "S6", "Full models on CPU: Qwen2.5-0.5B, OLMoE-1B-7B, OLMo-1B", "DONE",
     ["tests/test_void_model.py", "tests/test_void_dense.py"], ""),
    ("software", "S7", "Kimi K3.1 whole model on CPU with REAL weights (streamed), generation + state carry", "DONE",
     ["results/kimi_k31/gen_paris.json", "results/kimi_k31/state_carry_check.json"], "' Paris' '.' ' Paris'"),
    ("software", "S8", "Kimi ops (KDA, MLA/DSA latent, SiTU, AttnRes, sigmoid routing, shared experts) as C kernels", "DONE",
     ["tests/test_kimi_ops.py", "tests/test_kimi_real.py"], ""),
    ("software", "S9", "Kimi long context > 2048 positions (DSA top-k actually selecting)", "NOT DONE", [],
     "CPU cost ~15 min per decode token with streamed weights; needs the SSD mirror / more RAM"),
    ("software", "S10", "Security: loader fuzzing, defensive checks, storage safety", "DONE",
     ["tests/test_security.py", "tests/test_storage_safety.py"], ""),
    ("software", "S11", "Multi-device / expert-parallel simulator + Kimi EP placement analysis (real routing)", "DONE",
     ["tests/test_cluster.py", "results/kimi_k31/ep_analysis.json"], "ARCH-level"),
    ("software", "S12", "Kimi speed B1: dense weights as VOID Q8G64 + outlier split, whole model end to end", "DONE",
     ["results/kimi_k31/gen_paris_q8pack.json", "tests/test_kimi_pack.py", "docs/KIMI_SPEED_BOTTLENECKS.md"],
     "same tokens as BF16; dense bytes / forward 109.2 -> 58.3 GB (CPU)"),
    ("software", "S13", "Kimi PackStore: one-time packed copy (atomic, SHA-256, resume) read instead of BF16", "DONE",
     ["results/kimi_k31/pack_store_check.json", "tests/test_kimi_pack.py"],
     "real-weight check on layer 0 (disk here); all 93 layers needs the SSD (H-KIMI)"),
    ("software", "S14", "Kimi speed B2: expert cache / early fetch measured on real routes and activations", "PARTIAL",
     ["results/kimi_k31/expert_cache_sim.json", "results/kimi_k31/route_predict.json"],
     "measured and decided (no speculative fetch); layer-pinned cache not yet in the Kimi path"),
    ("software", "S15", "Kimi fixed benchmark harness with the mandatory metrics (TTFT, tok/s, RAM, CPU, I/O, quality)",
     "PARTIAL", ["tools/vz_kimi_bench.py", "results/bench/kimi_bench_smoke.json"],
     "harness built (one process per config and round, alternating order, all metrics); runs on the first N layers "
     "here; perplexity text and the laptop run still to do"),
    ("software", "S16", "Kimi speed B3: prefill (T > 1) kernel path, expert tensors without per-use copies", "PARTIAL",
     ["tests/test_kimi_real.py"], "zero-copy expert tensors done (bit-identical, 9.5 s / token of copies removed); "
     "prefill path open"),
    ("software", "S17", "Kimi per-operation profile (real weights) + disk benchmark + decode cost model", "DONE",
     ["results/kimi_k31/profile_ops.json", "results/kimi_k31/storage_container_disk.json",
      "results/kimi_k31/cost_model_decode.json"], "CPU / container disk; cost model ARCH"),
    ("software", "S18", "Kimi dense residency planner under the RAM budget (read once, never again)", "DONE",
     ["results/kimi_k31/resident_check.json", "results/kimi_k31/resident_plan_full_model.json"],
     "bit-identical; decode reads -46 % on layers 0-3; whole model -18 % at 14 GiB (ARCH)"),
    ("software", "S19", "Kimi: expert fetch overlapped with the dense stream (async I/O, no blocking after routing)",
     "DONE", ["results/kimi_k31/async_expert_check.json", "tests/test_kimi_real.py"],
     "bit-identical; decode expert wait -19 %, decode wall -5.5 % (CPU, network-bound: little compute to hide behind)"),
    ("software", "S20", "Kimi: experts computed in arrival order, reduced in canonical order (S19b)", "DONE",
     ["tests/test_kimi_real.py", "results/kimi_k31/async_expert_check_s19b.json"], "bit-identical (unit + real "
     "weights); no measurable gain over S19 in this container (network noise larger than the effect)"),
    ("software", "S21", "VOID EXPERT PREDICTOR: history / nearest-trace predictors on real Kimi routes", "DONE",
     ["results/kimi_k31/trace_predict.json"], "measured, NOT adopted: 32 % recall at 16 (below the 46-49 % "
     "next-router predictor); draft-route prediction is the next candidate"),
    ("software", "S22", "External projects analysed (licences, code, transferable techniques)", "DONE",
     ["docs/research/EXTERNAL_PROJECTS_ANALYSIS.md"], "MoE-Infinity, ExpertFlow, Specter, S2-MoE analysed; StreamEP "
     "core code (StreamInfer) missing from its archive; ExpertFlow-Apple not received"),
    ("software", "S23", "VOID speculative policy units: byte-cost draft gate, adaptive draft length, verify bytes",
     "DONE", ["tests/test_spec_policy.py"], "pure policy; thresholds to calibrate on the laptop"),
    ("software", "S25", "VOID MEMORY: cost-aware prefetch admission unit (window budget + causal per-rank hit estimate)",
     "DONE", ["tests/test_prefetch_admission.py", "results/kimi_k31/prefetch_admission.json", "tests/test_kimi_real.py"],
     "unit + ARCH eval on real routes (FIFO over-issue worse than no prefetch; window bound never worse); wired into "
     "the Kimi executor with the layer's own router as predictor (bit-identical, tested); gain measured by S15"),
    ("software", "S24", "VOID TOKEN DRAFTER: expert-sparse self-draft + routing capture on real Kimi weights",
     "PARTIAL", ["tests/test_kimi_real.py", "results/kimi_k31/selfdraft_bytes_model.json",
      "results/kimi_k31/selfdraft_d4.json", "results/kimi_k31/selfdraft_d16.json"],
     "bytes model: self-draft loses on a storage-bound laptop (0.53-0.98x), RAM-resident drafter 1.3-2.1x (ARCH); "
     "real weights (one prompt): 16-expert control 3/3 tokens, 4 experts 2/3, routing capture 81 %, draft expert "
     "bytes -73 % (results/kimi_k31/selfdraft_d4.json, selfdraft_d16.json)"),
    ("software", "S26", "VOID MEMORY SCHEDULER (I/O): coalesced sequential runs + demand-first priority reads",
     "DONE", ["tests/test_hub_io.py", "results/bench/kimi_bench_io_ab.json"], "bit-identical; S15 A/B (CPU, 4 "
     "layers, 2 rounds): TPOT -10.0 %, prefill -16.7 %, decode expert wait 22.9 -> 4.5 s; peak RAM +2.9 GB; admission "
     "(S25) on top: no gain beyond noise"),
    ("software", "S27", "VOID ADAPTIVE PRECISION: per-tensor Q4 / Q8 format map + per-role sensitivity on real weights",
     "PARTIAL", ["tools/vz_kimi_precision_check.py", "results/kimi_k31/precision_check.json"], "real weights, 4 layers "
     "vs BF16: Q4 on kda.qkv / attn.gate / attn.o / moe.latent passes the strict (prefill) gate, -19.67 GB per token "
     "(ARCH); shared expert fails; Q4 everywhere fails (routes 96.9 %); whole-model token check required before adoption"),
    ("software", "S28", "VOID MULTI-TOKEN ENGINE: verify pass with per-token KDA state / conv snapshots + rollback",
     "DONE", ["tests/test_multitoken.py", "tools/vz_kimi_verify_cost.py"], "exact vs sequential (tested); cost on "
     "real weights: results/kimi_k31/verify_cost.json"),
    ("software", "S29", "VOID DRAFT ENGINE v0: prompt-lookup drafter + exact greedy speculative loop", "PARTIAL",
     ["tests/test_draft_engine.py", "tools/vz_draft_engine.py"], "output = greedy decoding (tested); whole-model net "
     "speed-up and a RAM-resident neural drafter not yet measured"),
    ("software", "S30", "VOID MULTIPLICATIVE ACCELERATION ledger: one baseline, 10-category split, staged combination,"
     " Amdahl bounds", "DONE", ["tools/vz_multiplicative.py", "docs/VOID_ZERO_MULTIPLICATIVE_ACCELERATION.md"],
     "old baseline 897.8 s per token (CPU, measured); laptop rows ARCH with bandwidth as a parameter; 1600x NOT "
     "achieved (best laptop ARCH ~48x incl. the platform change; only the weight-stationary ARCH model is below it)"),
    ("software", "S31", "VOID MASSIVE PARALLEL scheduler + simulator: Kimi decode token on 16-1600 units (exact shapes, "
     "real routes)", "DONE", ["tools/vz_parallel_sim.py", "results/kimi_k31/parallel_sim.json", "tests/test_parallel.py"],
     "ARCH: hierarchical interconnect 795x over one unit at 1600 units (efficiency 0.50); laptop storage-bound at every "
     "unit count; whole-expert placement idles 46-95 %"),
    ("software", "S32", "VOID MASSIVE PARALLEL real execution: Kimi routed experts by N logical workers on P physical "
     "workers inside the real executor", "PARTIAL", ["tools/vz_parallel_exec.py", "tests/test_parallel.py"],
     "bit-identical for 1-1600 logical workers (tested); real-weight run results/kimi_k31/parallel_check.json; KDA / "
     "attention / dense stages not yet through the engine"),
    ("software", "S33", "VOID RESUME: execution checkpoint of the Kimi executor (atomic pointer commit, SHA-256) + "
     "generate --checkpoint / --resume", "DONE", ["tools/vz_kimi_real.py", "tests/test_resume.py"],
     "interrupted + resumed == uninterrupted bit for bit; corrupt / foreign / too-small checkpoints refused; crash at the "
     "commit keeps the previous checkpoint (CPU tests)"),
    ("software", "S34", "VOID ADAPTIVE COMPUTE: dynamic logical -> physical rebalancing in ParallelExperts", "DONE",
     ["tools/vz_parallel_exec.py", "tests/test_parallel.py"], "bit-identical 4-1600 logical workers; with one congested "
     "physical worker < 0.8x the static time (CPU test); real-weight static vs dynamic in parallel_check.json"),
    ("software", "S35", "VOID RUNTIME for Kimi: existing engines composed in the execution path, monitoring, fault -> "
     "restore -> retry, strict Q4 policy", "PARTIAL", ["tools/vz_kimi_runtime.py", "tests/test_runtime.py",
                                                       "docs/VOID_ZERO_RUNTIME_ARCHITECTURE.md"],
     "fault-injection test gives the uninterrupted outputs; Q4 refused for roles that failed the gate, none adopted by "
     "default; real-weight base vs runtime run: results/kimi_k31/runtime_check.json"),
    ("software", "S36", "VOID DISTRIBUTED MEMORY: placement map of the exact Kimi tensors on N units + RAM + SSD", "DONE",
     ["tools/vz_dist_mem.py", "results/kimi_k31/dist_mem.json", "tests/test_runtime.py"],
     "ARCH: every row owned once, no duplicated matrix bytes; out-of-sample heat: any SSD spill makes the token "
     "SSD-bound (0.3-62 s); whole model in units (256 x 8 GB / 512 x 4 GB) -> 5.9 / 3.2 ms data movement"),
    ("software", "S37", "Multi-token verify on real weights: cost T=1-4 and discrepancy diagnosis", "PARTIAL",
     ["results/kimi_k31/verify_cost.json", "results/kimi_k31/verify_diag.json", "tools/vz_kimi_verify_diag.py"],
     "4 tokens per pass cost 1.84x one token (CPU compute); T>=2 differs from sequential by 0.135: localised to layer-1 "
     "MoE output of the 2nd token (1.9e-3) -> 2 expert flips in layer 3; kernels proven row-independent; cause open"),
    ("architecture", "A13", "Interconnect study v2: crossbar, hierarchical cluster size, dataflow sync, barrier tree, "
     "exact KDA row split", "DONE", ["results/kimi_k31/parallel_sim.json", "tools/vz_parallel_sim.py"],
     "ARCH 1600 units: hier 1.483 -> 1.237 ms (eff 0.50 -> 0.60); mesh 2.25 -> 1.78 ms; crossbar loses and is "
     "unbuildable (2.56 M crosspoints)"),
    ("hardware", "H10", "VOID task-pull dispatcher RTL (dynamic load balancing)", "DONE",
     ["rtl/vz_task_pull.sv", "tests/test_rtl_task_pull.py", "rtl/formal/fv_task_pull.ys",
      "results/kimi_k31/task_pull_hdl.json", "results/kimi_k31/task_pull_synth_xcup.txt"],
     "HDL-SIM on real Kimi routes: 2,594 vs 8,960 cycles static with a 4x slow unit (bound 2,521); FORMAL k-induction "
     "proof + mutation check; SYNTH-EST 64 units ~1,780 LUT"),
    ("architecture", "A11", "Multi-engine streaming (barrier-free) EP model on real Kimi routes", "DONE",
     ["results/kimi_k31/ep_stream_sim.json"], "ARCH: 1.15-1.69x with engine-resident weights; loses when weights "
     "are re-read per micro-batch; RTL queues not built"),
    ("architecture", "A12", "VOID PARALLEL INTERCONNECT: mesh / unicast / ring / hierarchical compared on the Kimi token",
     "PARTIAL", ["docs/VOID_MASSIVE_PARALLEL_ARCHITECTURE.md", "docs/VOID_PARALLEL_BENCHMARKS.md"],
     "ARCH: hierarchical 16-unit clusters chosen; RTL for cluster crossbar, hierarchical multicast, barrier tree and "
     "shard dispatch not yet built"),
    # ------------------------------------------------------------------ architecture
    ("architecture", "A1", "VZX-H v2 ISA + translator VZX -> VZX-H (one connected path)", "DONE",
     ["tests/test_e2e_hw_path.py", "tests/test_vzx2h2_q8pair.py"], ""),
    ("architecture", "A2", "QMV with Q4 / Q8-as-Q4 / MXFP4 / BF16-as-Q4-planes", "DONE",
     ["results/a_items/qmv_mx.json", "results/a_items/qmv_bf16.json"], "BF16 = 4 Q4 passes (2.55x cycles)"),
    ("architecture", "A3", "Attention (ATTD, GQA, online softmax streaming) incl. Kimi MLA on HDL", "DONE",
     ["results/a_items/a2_stream_results.json", "results/kimi_k31/prefill_paris_hdl_mla.json"], ""),
    ("architecture", "A4", "MoE routing (sigmoid, bias, top-k) incl. 736 real Kimi routes on HDL", "DONE",
     ["results/kimi_k31/prefill_paris_hdl_route.json", "results/a_items/topk_results.json"], ""),
    ("architecture", "A5", "DMA (multi-outstanding, 256-bit), NoC (VC mesh), multi-engine, EP", "DONE",
     ["results/a_items/dma_w.json", "results/a_items/mesh_vc_results.json", "results/a_items/multi_engine_e2e_r2_ep.json"], ""),
    ("architecture", "A6", "Kimi DSA indexer on the engine (scores + top-k over > 2048 positions)", "DONE",
     ["rtl/vz_topk_radix.sv", "tests/test_rtl_dsa_indexer.py", "results/kimi_k31/dsa_indexer_hdl.json"],
     "HDL-SIM n = 4096, 32 heads x 128, top-2048: MV + RELU (op 22) + VM + TOPKD (op 10, exact radix select), bit-exact "
     "vs model, scores 2.1e-7 vs float64, selection == C runtime 2048 / 2048; SYNTHETIC inputs (Kimi shapes)"),
    ("architecture", "A7", "Shared-x quantisation across engines (decided by measurement: not implemented)", "DONE",
     ["results/a_items/shared_xq_measure.json"], "saves engine-cycles, not latency"),
    ("architecture", "A8", "Reliability: error codes / range checks in every unit", "DONE", ["tests/test_rtl_a5.py"], ""),
    ("architecture", "A9", "Reliability: ECC / parity on memories and links", "PARTIAL",
     ["rtl/vz_ecc_secded.sv", "tests/test_rtl_ecc.py", "results/a_items/ecc_results.json",
      "results/a_items/formal/formal_ecc_k64.txt", "results/a_items/ecc_synth.txt", "rtl/vz_mem_ecc.sv",
      "tests/test_rtl_mem_ecc.py", "results/a_items/mem_ecc_results.json", "rtl/tb/tb_mem_ecc_scrub.sv",
      "results/a_items/mem_ecc_scrub.json"],
     "SECDED codec PROVEN (K 8/32/64, every word, every 1-/2-bit error; mutation caught; K 256 TIMEOUT) and on every "
     "VC-mesh link (ECC = 1): 1 wire flipped per cycle -> all flits correct, 2 -> detected, never mis-corrected "
     "(HDL-SIM). Memory words: rtl/vz_mem_ecc.sv (K 32 -> 39-bit words): 448 single-hit reads corrected, 419 double-hit "
     "reads flagged, 0 wrong of 10 000 (mutation caught). Scrubbing (SCRUB = 1: write-back + idle patrol, +351 cells "
     "SYNTH-EST): 288 single-bit soft errors over 12 rounds with racing host writes -> 283 scrubbed, 3 600 reads all "
     "clean, 0 uncorrectable; SCRUB = 0 on the same stimulus -> 518 uncorrectable reads (HDL-SIM; mutation caught). "
     "Not yet: the protected memory inside engine2 (its data memory is the VPU's multi-port array)"),
    ("architecture", "A10", "Tanh / SiTU as one microcode op (accuracy: composed form 8.1e-6 vs float64)", "DONE",
     ["tests/test_rtl_tanh.py", "results/kimi_k31/situ_tanh_hdl.json", "tools/vz_vpu.py"],
     "TANH = VPU op 21, one microprogram (expm1 without the final +1, no cancellation): <= 2.6e-7 rel at every scale; "
     "real layer-0 SiTU (270,336 elements) on engine2 HDL 2.4e-7 vs float64 (was 8.1e-6), bit-exact vs model"),
    # ------------------------------------------------------------------ RTL (HDL-SIM)
    ("rtl", "R1", "Compute tile / QMV unit / lanes (Q4, Q8, MXFP4) bit-exact vs model", "DONE",
     ["tests/test_rtl.py", "tests/test_rtl_qmv_mx.py", "tests/test_rtl_mx_lane.py"], ""),
    ("rtl", "R2", "SIMD VPU (microcode), pipelined fp32 add / mul", "DONE", ["tests/test_rtl_simd.py", "tests/test_rtl_fmul.py"], ""),
    ("rtl", "R3", "engine2 sequencer + ATTD + MoE + DMA, AXI board wrapper", "DONE",
     ["tests/test_rtl_engine.py", "tests/test_fpga_board_engine2.py"], ""),
    ("rtl", "R4", "VC mesh, host bridge, multi-engine top", "DONE",
     ["tests/test_rtl_mesh_vc.py", "tests/test_rtl_multi_engine_r2.py"], ""),
    ("rtl", "R5", "Full models on the engine RTL: Qwen2.5-0.5B, OLMoE-1B-7B (16 layers), OLMo-1B", "DONE",
     ["results/full_model/qwen2_5_0_5b_engine.json", "results/full_model/olmoe_1b_7b_engine.json",
      "results/full_model/olmo_1b_engine.json"], ""),
    ("rtl", "R6", "Kimi on HDL with real data: routing (92 layers), MLA (24 layers), KDA core (layer 0), SiTU, AttnRes, "
                  "2 real MXFP4 experts", "DONE",
     ["results/kimi_k31/prefill_paris_hdl_route.json", "results/kimi_k31/prefill_paris_hdl_mla.json",
      "results/kimi_k31/capture_paris_hdl_layer.json"], ""),
    ("rtl", "R7", "Kimi BF16 projections on HDL with real weights", "DONE",
     ["results/a_items/qmv_bf16.json", "tests/test_rtl_kimi_bf16_real.py", "results/kimi_k31/bf16_real_hdl.json"],
     "real layer-0 b_proj / f_a_proj (K 7168) on engine2 HDL, real input: bit-exact vs model, 0.10-0.30 % vs float64; "
     "the matrix reproduces the captured CPU beta logits (2e-7)"),
    ("rtl", "R8", "Kimi whole-model HDL simulation (all 93 layers, all experts, one token)", "NOT DONE", [],
     "every op class has run on HDL with real data; the whole chain (~ 10^10+ cycles) was not simulated"),
    ("rtl", "R9", "Kimi on the multi-engine RTL", "PARTIAL",
     ["tests/test_rtl_kimi_multi_engine.py", "results/kimi_k31/multi_engine_kimi_hdl.json"],
     "real layer-0 BF16 projections tensor-parallel on 3 engines over the VC mesh: y and engine-0 memory bit-exact "
     "vs one engine (HDL-SIM). A whole Kimi layer / routed experts on the multi-engine top not yet run"),
    ("rtl", "R10", "Streaming (barrier-free) EP dispatch queue: per-engine FIFOs, credits, per-micro-batch completion",
     "DONE", ["tests/test_rtl_ep_dispatch.py", "results/a_items/ep_dispatch_rtl.json",
              "results/a_items/hdl/synth_xcup_vz_ep_dispatch.txt"],
     "HDL-SIM on real Kimi routes (960 descriptors, 3 seeds); SYNTH-EST 1,542 LUT / 165 FF (N 4); FORMAL safety invariants PROVEN (F9)"),
    # ------------------------------------------------------------------ formal
    ("formal", "F1", "QMV unit control / AXI / memory port (OUTS 2/4, MW 1/8, MXF 0/1)", "DONE",
     ["results/a_items/formal/formal_qmv_unit_mxf1_outs4_mw8_w512.txt"], "PROVEN"),
    ("formal", "F2", "QMV unit OUTS 8", "PARTIAL", ["results/a_items/formal/formal_qmv_unit_outs8_mw8_w512_R_10800s.txt"],
     "TIMEOUT (base cases only) - used by the FPGA board build"),
    ("formal", "F3", "Q4 / Q8 / MXFP4 lane datapath (per element position)", "DONE",
     ["results/a_items/formal/formal_mx_lane.txt", "results/h9/formal_fv_q4_lane_el0.txt"], "PROVEN"),
    ("formal", "F4", "engine2 sequencer, SIMD VPU control, DMA (mo, 64 / 256-bit)", "DONE",
     ["results/a_items/formal/formal_engine2_sequencer.txt", "results/a_items/formal/formal_vpu_simd_control.txt",
      "results/a_items/formal/formal_dma_w_axi_dw256.txt"], "PROVEN"),
    ("formal", "F5", "MoE top-k", "DONE", ["results/a_items/formal/formal_moe_topk.txt"], "PROVEN"),
    ("formal", "F6", "Mesh routers (3x3, all positions), bounded wait, host bridge, node agent", "DONE",
     ["results/a_items/formal/formal_mesh_router_vc_x1_y1.txt", "results/a_items/formal/formal_node_agent.txt"], "PROVEN"),
    ("formal", "F7", "Whole-mesh delivery / latency bound (multi-engine communication)", "PARTIAL",
     ["results/a_items/formal/formal_mesh_vc_deliver_z3.txt"], "bounded only; TIMEOUT / solver OOM"),
    ("formal", "F8", "Attention datapath (ATTD) and fp32 arithmetic units", "DONE",
     ["results/a_items/formal/formal_fp32_fadd_split.txt", "results/a_items/formal/formal_fp32_fadd_mutation.txt",
      "results/a_items/formal/formal_fp32_fmul_split.txt", "results/a_items/formal/formal_fp32_fmul_split_mutation.txt",
      "results/a_items/formal/formal_attn2_seq.txt", "results/a_items/formal/formal_attn2_seq_mutation.txt"],
     "fp32 adder == fp_add PROVEN; pipelined multiplier == fp_mul PROVEN by split proof (z3 product lemma + SAT, the "
     "direct proof TIMEOUT kept); ATTD command sequencer PROVEN for every descriptor and any VPU behaviour (k-induction, "
     "4.5 s; 5 mutants not proven). Not formal: the VPU microprograms (exp, recip) built from these units - HDL-SIM "
     "bit-exact only"),
    ("formal", "F9", "Streaming EP dispatch queue: credits, FIFO bounds, completion safety (k-induction)", "DONE",
     ["results/a_items/formal/formal_ep_dispatch.txt"],
     "PROVEN, 3 mutants caught; tag-level ordering covered by HDL-SIM only"),
    # ------------------------------------------------------------------ tests
    ("tests", "T1", "Full regression at the final HEAD (all suites PASS)", "@REGRESSION", [], ""),
    ("tests", "T2", "OOM / ENOSPC failures re-run in isolation", "@ISOLATED", [], ""),
    ("tests", "T3", "Kimi real-weights CPU tests (generation, state carry, HDL replays) recorded", "DONE",
     ["results/kimi_k31/gen_paris.json", "results/kimi_k31/capture_paris_hdl_layer.json"],
     "long runs, outside the regression"),
    # ------------------------------------------------------------------ FPGA readiness
    ("fpga", "P1", "Board top / AXI wrapper + driver architecture", "DONE",
     ["rtl/vz_engine2_axi.sv", "docs/VOID_ZERO_FPGA_DEPLOYMENT.md"], ""),
    ("fpga", "P2", "Constraints templates (xdc / sdc), build scripts (Vivado / Quartus templates)", "DONE",
     ["fpga/constraints/vz_engine2_axi.xdc.template", "fpga/vivado/build_engine2.tcl.template"], "templates, unvalidated"),
    ("fpga", "P3", "Vendor-free synthesis estimate of the engine (Yosys)", "DONE",
     ["fpga/yosys/synth_engine2_small.ys"], "SYNTH-EST, small parameters"),
    ("fpga", "P4", "Testbenches + simulation scripts for board-level wrapper", "DONE", ["rtl/tb/tb_engine2_axi.sv"], ""),
    ("fpga", "P5", "Vendor synthesis, place & route, timing closure", "BLOCKED", [], "needs vendor tools + a chosen board"),
    ("fpga", "P6", "Bitstream load + on-board run + measured cycles", "BLOCKED", [], "needs an FPGA board"),
    # ------------------------------------------------------------------ ASIC readiness
    ("asic", "C1", "RTL structure review (one clock, no latches, SRAM-shaped memories)", "DONE",
     ["docs/REPORT_ASIC_READINESS.md", "asic/scripts/synth_generic.ys"], ""),
    ("asic", "C2", "Timing constraints template (SDC)", "DONE", ["asic/constraints/vz_engine2_axi.sdc.template"], "template"),
    ("asic", "C3", "DFT: full-scan insertion + verification; power intent", "PARTIAL",
     ["tools/vz_scan_insert.py", "results/a_items/dft_scan.json", "tests/test_dft_scan.py",
      "asic/constraints/vz_multi_engine2.upf.template"],
     "scan chains inserted on 6 blocks (generic cells): FORMAL equivalence with scan_en = 0, HDL-SIM shift test, "
     "2 mutations caught; MBIST: see C4; UPF power intent written as a TEMPLATE (always-on mesh, one switchable "
     "domain per engine, isolation, no retention) - NOT verified (no UPF tool / PDK), power-switch register not in RTL"),
    ("asic", "C4", "SRAM macro wrappers + MBIST", "PARTIAL",
     ["rtl/vz_mbist.sv", "rtl/vz_sram_wrap.sv", "tests/test_rtl_mbist.py", "results/a_items/mbist_results.json"],
     "March C- MBIST controller + SRAM wrapper with BIST port (HDL-SIM): 300 / 300 injected faults detected "
     "(stuck-at, transition, coupling rising / falling, address decoder; 60 each), 0 false fails, 10 n + 3 cycles; "
     "2 mutations lose 68 / 17 detections; SYNTH-EST 98 LUT + 72 FF (AW 10). Not done: the compiled SRAM macro behind "
     "the wrapper and its timing (needs an SRAM compiler / PDK); intra-word coupling backgrounds"),
    ("asic", "C5", "Technology synthesis, STA, power estimate", "BLOCKED", [], "needs a PDK + tools"),
    ("asic", "C6", "Floorplan, P&R, sign-off, tape-out", "BLOCKED", [], "needs a PDK, tools, a foundry"),
    # ------------------------------------------------------------------ hardware-dependent acceptance (listed, not scored)
]

HW_ONLY = [
    ("H-SSD", "Real external 5 TB SSD acceptance (streaming / resume / bandwidth measured)", "laptop + SSD"),
    ("H-FPGA", "Engine on an FPGA board: P&R, timing, on-board bit-exact run, measured cycles / bandwidth", "FPGA board"),
    ("H-ASIC", "Any ASIC result (area, frequency, power)", "PDK + SRAM compiler + tools"),
    ("H-PERF", "Tokens/s, frequency, power of VOID hardware; comparison with NVIDIA", "VOID hardware (FPGA or ASIC)"),
    ("H-KIMI", "Kimi K3.1 from a local checkpoint copy (1.56 TB) with SSD streaming", "laptop + 5 TB SSD"),
]

RERUNS = [
    "After SPEED-B1/B2 (new C quantiser vz_quant_bf16, pack store): the 9 suites touching the changed code re-run at "
    "feb7357: 90 tests OK, 2 skipped (opt-in network) (results/regression_speed_b1/SUMMARY.txt); the full 60-suite "
    "regression is from 3d8fc94.",
    "test_full_model_engine: OOM-killed in R-1 and in isolated re-run 1 (concurrent jobs + leaked /dev/shm images); "
    "leak fixed (3d8fc94); final regression 4 / 4 PASS (results/regression_2026-12-05_final/).",
    "QMV unit formal MXF 0: OOM-killed by a concurrent job (kept as _OOMKILLED); re-run alone: PROVEN.",
    "Kimi HDL layer replay: first run interrupted (full-memory load / dump per program, log kept); harness fixed, re-run "
    "complete.",
    "ASIC generic synthesis: -flatten OOM-killed, memory_map bad_alloc (log kept); re-run with memories kept as macros: "
    "QMX 0 / 1 complete.",
    "QMV unit OUTS 8 formal: TIMEOUT at 3,600 s and 10,800 s (recorded, not counted).",
    "Per-role Q4 precision check: first run OOM-killed at 10.9 GB (unbounded weight memo, 16 GB container; log kept as "
    "results/kimi_k31/precision_check_OOMKILLED.log); memo capped (VZ_MEMO_GB, same bytes) and re-run.",
    "verify_cost (real weights): first re-run OOM-killed after T=3 (log verify_cost_T1-3_OOMKILLED.log); re-run alone "
    "completed T=1-4.",
    "parallel_check (real weights): first run OOM-killed (parallel_check_OOMKILLED.log); second run crashed on a "
    "result-key clash (wall_s) after the serial row (parallel_check_KEYERROR.log); fixed and re-run.",
    "Full test suite in one process OOM-killed (6.3 GB RSS) while a real-weight diagnosis ran beside it: not counted; "
    "re-run one file per process after the real-weight chain.",
    "Measurement queue deadlock: wait loops using pgrep -f matched each other's command lines; replaced by one "
    "sequential chain script.",
]

NEXT = [
    "Directive (f) resume point: finish the chain (BF16 verify diagnosis, parallel static/dynamic on real weights, "
    "runtime check, suite per file); locate and fix the verify discrepancy; KDA row split in the executor and RTL; "
    "hierarchical task-puller top; whole-model Q4 token check.",
    "VOID MASSIVE PARALLEL: KDA / attention heads and dense stages through the logical-worker engine (real weights, "
    "bit-identical); then RTL: shard dispatch (vz_ep_dispatch), cluster crossbar + hierarchical multicast, barrier tree, "
    "multi-engine beyond 3 engines in HDL-SIM against ParallelExperts.",
    "Multiplicative ledger (S30): feed the measured verify cost, Q4 slice-gate roles and X1/X2/X5 results; whole-model "
    "token check of the Q4 roles that pass; a RAM-resident neural drafter with measured acceptance on Kimi; then the "
    "laptop SSD bandwidth in place of the parameter.",
    "Kimi speed (docs/KIMI_SPEED_BOTTLENECKS.md): per-tensor Q4/Q8 by measured sensitivity, layer-pinned expert cache, "
    "prefill kernel path (S14-S16); on the laptop: PackStore of all layers on the SSD, measured bandwidth and time "
    "per token.",
    "Laptop + 5 TB SSD: tools/vz_kimi_hub.py mirror (resumable, SHA-checked), then Kimi from the local copy and long "
    "context > 2048 (S9, A6).",
    "Without hardware: Kimi BF16 projections with real matrices on HDL (R7), a dedicated tanh op (A10), formal for the "
    "attention / fp32 datapath (F8), Kimi on the multi-engine RTL (R9).",
    "FPGA board: fill the @@ placeholders, vendor synthesis + timing, on-board bit-exact run (P5, P6).",
    "PDK: SRAM macros for asic_mem_list.json, technology synthesis + STA + power (C4, C5).",
]


STRATEGY = [
    "**Directive (c) — new execution architecture** (docs/VOID_ZERO_EXECUTION_ARCHITECTURE.md): X1 neural shortcut "
    "(BF16 in place, derived-matrix residency), X2 parallel thinking + X5 dynamic execution (dependency-graph "
    "scheduler, critical path), X3 model companion (draft + multi-token verify, S28 / S29), X4 compute-in-memory "
    "(weight-stationary ARCH model: 162x / 48x less data moved at 16 / 64 engines; experts row-sharded). Every "
    "prototype keeps Kimi's computation identical or is measured against the BF16 reference; no layer is skipped.",
    "**Directive (d) — VOID MULTIPLICATIVE ACCELERATION ENGINE** (docs/VOID_ZERO_MULTIPLICATIVE_ACCELERATION.md, "
    "S30): one baseline (old whole-model token 897.8 s, CPU), ten time categories, each improvement alone and "
    "combined on one state (no double counting), Amdahl bounds, GPU gap PUB only. Ambition 1600x (0.561 s per token "
    "vs the old baseline) — NOT achieved, NOT claimed.",
    "**Directive (e) — VOID MASSIVE PARALLEL COMPUTING** (docs/VOID_MASSIVE_PARALLEL_ARCHITECTURE.md, "
    "docs/VOID_PARALLEL_BENCHMARKS.md; S31, S32, A12): many execution units instead of one faster unit; 16 / 64 / 256 "
    "/ 512 / 1600 logical units simulated on the real Kimi token (ARCH) and the routed experts executed by logical "
    "workers in the real executor (bit-identical, CPU). 1600 units are NOT claimed to give 1600x.",
    "**Directive (f) — independent, scalable VOID architecture** (docs/VOID_ZERO_RUNTIME_ARCHITECTURE.md; S33-S37, A13, "
    "H10): VOID Distributed Memory (placement map, SSD never treated as RAM), resume after interruption, Predictive "
    "Execution (S25 + accuracy / wasted bytes), Adaptive Compute (dynamic rebalancing in software and RTL, precision "
    "only after the BF16 gate), interconnect v2, a Kimi runtime composing the existing engines. Existing engines "
    "improved, none duplicated; vision / audio not run, not claimed.",
]


def git(*a):
    return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()


def resolve(items, reg):
    out = []
    for area, iid, item, status, ev, note in items:
        if status == "@REGRESSION":
            if reg is None:
                status, note = "NOT DONE", "final regression not run yet"
            else:
                ok = reg["fail"] == 0
                status = "DONE" if ok else "PARTIAL"
                note = f"{reg['pass']} PASS / {reg['fail']} FAIL / {reg['skip']} SKIP ({reg['path']})"
                ev = [reg["path"]]
        elif status == "@ISOLATED":
            if reg is not None and "isolated_ok" not in reg and reg.get("path"):
                side = os.path.join(ROOT, os.path.dirname(reg["path"]), "ISOLATED.json")   # recorded next to the run
                if os.path.exists(side):
                    with open(side) as f:
                        reg.update({k: v for k, v in json.load(f).items() if k.startswith("isolated")})
            status = "DONE" if reg and reg.get("isolated_ok") else "NOT DONE"
            note = reg.get("isolated_note", "") if reg else "pending"
        missing = [p for p in ev if not os.path.exists(os.path.join(ROOT, p))]
        if missing and status in ("DONE", "PARTIAL"):
            status, note = "EVIDENCE MISSING", "missing: " + ", ".join(missing)
        out.append((area, iid, item, status, ev, note))
    return out


def pct(rows):
    return 100.0 * sum(SCORE.get(r[3], 0.0) for r in rows) / len(rows)


def main():
    reg = None
    if len(sys.argv) > 1:
        d = json.load(open(sys.argv[1]))
        tests = [t for s in d["suites"].values() for t in s["tests"]]
        reg = dict(path=os.path.relpath(os.path.abspath(sys.argv[1]), ROOT),
                   **{k: sum(1 for t in tests if t[1] == v) for k, v in
                               (("pass", "PASS"), ("fail", "FAIL"), ("skip", "SKIPPED"))})
        if len(sys.argv) > 2:
            reg["isolated_ok"] = sys.argv[2] == "isolated_ok"
            reg["isolated_note"] = sys.argv[3] if len(sys.argv) > 3 else ""
    rows = resolve(ITEMS, reg)
    areas = [("software", "Software"), ("architecture", "Architecture"), ("rtl", "RTL (HDL-SIM)"), ("formal", "Formal"),
             ("tests", "Tests")]
    hw = [("fpga", "FPGA readiness"), ("asic", "ASIC readiness")]
    L = ["# VOID ZERO — MASTER PROGRESS", "",
         f"Generated by `tools/vz_master_progress.py` at commit `{git('rev-parse', '--short', 'HEAD')}` "
         f"(branch `{os.environ.get('VZ_BRANCH') or git('rev-parse', '--abbrev-ref', 'HEAD')}`).", "",
         "**Scoring rule (fixed):** every item of an area weighs the same; DONE = 1, PARTIAL = 0.5, NOT DONE = 0, "
         "BLOCKED = 0. An item is DONE / PARTIAL only if its evidence files exist (checked by the script). Development "
         "completion and hardware readiness are separate; BLOCKED items are never counted as done. Labels of every "
         "number in the evidence: CPU / ARCH-SIM / HDL-SIM / FORMAL / SYNTH-EST; there is no FPGA or ASIC result.", "",
         "## Development completion", "", "| Area | Items | DONE | PARTIAL | NOT DONE | Completion |", "|---|---|---|---|---|---|"]
    for a, name in areas:
        r = [x for x in rows if x[0] == a]
        c = lambda s: sum(1 for x in r if x[3] == s)  # noqa: E731
        L.append(f"| {name} | {len(r)} | {c('DONE')} | {c('PARTIAL')} | {len(r) - c('DONE') - c('PARTIAL')} | "
                 f"**{pct(r):.0f} %** |")
    L += ["", "## Hardware readiness (preparation only; nothing ran on hardware)", "",
          "| Area | Items | DONE | PARTIAL | BLOCKED by hardware / PDK | Readiness | Share blocked |", "|---|---|---|---|---|---|---|"]
    for a, name in hw:
        r = [x for x in rows if x[0] == a]
        c = lambda s: sum(1 for x in r if x[3] == s)  # noqa: E731
        L.append(f"| {name} | {len(r)} | {c('DONE')} | {c('PARTIAL')} | {c('BLOCKED')} | **{pct(r):.0f} %** | "
                 f"{100 * c('BLOCKED') / len(r):.0f} % |")
    for a, name in areas + hw:
        L += ["", f"### {name}", "", "| Id | Item | Status | Evidence | Note |", "|---|---|---|---|---|"]
        for x in rows:
            if x[0] == a:
                ev = "<br>".join(f"`{p}`" for p in x[4]) or "—"
                L.append(f"| {x[1]} | {x[2]} | **{x[3]}** | {ev} | {x[5]} |")
    L += ["", "## Hardware-dependent acceptance (outside the percentages; all BLOCKED here)", "",
          "| Id | What | Needs |", "|---|---|---|"]
    L += [f"| {i} | {w} | {n} |" for i, w, n in HW_ONLY]
    L += ["", "## Summary lists", "",
          "**Completed:** " + ", ".join(f"{x[1]}" for x in rows if x[3] == "DONE") + ".", "",
          "**Partial:** " + (", ".join(f"{x[1]} ({x[2]})" for x in rows if x[3] == "PARTIAL") or "none") + ".", "",
          "**Remaining (development; S9 / A6 need the laptop + SSD for practical run times):** " +
          (", ".join(f"{x[1]} ({x[2]})" for x in rows if x[3] == "NOT DONE") or "none") + ".", "",
          "**Blocked by hardware / PDK / tools:** " +
          ", ".join(f"{x[1]}" for x in rows if x[3] == "BLOCKED") + ", " + ", ".join(i for i, _, _ in HW_ONLY) + ".", "",
          "## Re-runs (kept with their failed / interrupted first attempts)", ""]
    L += [f"* {r}" for r in RERUNS]
    L += ["", "## Strategy directions (owner directives; status in the rows above)", ""] + [f"* {x}" for x in STRATEGY]
    L += ["", "## Last commits", "", "```", git("log", "--oneline", "-8"), "```", "", "## Next step", ""]
    L += [f"{i}. {n}" for i, n in enumerate(NEXT, 1)]
    print("\n".join(L))


if __name__ == "__main__":
    main()
