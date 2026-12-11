# Executive summary

Date 2026-12-06. Branch `claude/void-zero-memory-computing-qcfhzy`. This file opens the two consolidated documents:

* **VOID_ZERO_REPORT.pdf** — status and results: this summary, master progress, the final pre-hardware completion
  report, the Kimi speed report, the Kimi benchmark, the GPU comparison rules and the change log.
* **VOID_ZERO_REVIEW.pdf** — technical review: repository audit, architecture review, security audit, formal
  verification report, external-projects analysis, the new VOID architecture, the memory / intelligence / speculative
  / multi-engine engine documents.

**Labels.** Every number carries one: CPU (measured in this 4-core / 16 GB container), ARCH (architecture model),
HDL-SIM (RTL simulation; cycles only), FORMAL (machine proof), SYNTH-EST (Yosys cell counts). **There is no FPGA and no
ASIC result**, and no tokens/s, frequency, power, NVIDIA or 3X claim is made for VOID hardware.

## 1. Where the project stands

| Area | Completion | Comment |
|---|---|---|
| Software | 85 % | VOID LANG → voidc → VZX → CPU runtime; Kimi K3.1 whole model on CPU with real weights |
| Architecture | 92 % | engine2, VC mesh with SECDED ECC, multi-engine EP, DSA indexer + exact top-k on the engine |
| RTL (HDL-SIM) | 85 % | Qwen / OLMoE / OLMo whole models on engine2; all Kimi op classes on HDL with real data; real BF16 matrices on 1 and 3 engines |
| Formal | 89 % | ECC codec, fp32 adder and multiplier, ATTD sequencer, engine2 with TOPKD PROVEN; QMV OUTS 8 and whole-mesh delivery still time out |
| Tests | 100 % | regression suite (2026-12-11: 23/23 suites pass, `results/regression_2026-12-11_pre_hw`) |
| FPGA readiness | 67 % | wrapper, driver, scripts; blocked by board |
| ASIC readiness | 50 % | scan, MBIST + SRAM wrapper, UPF template done here; blocked by PDK / SRAM compiler / tools |

## 2. What works

* **Kimi K3.1 Pro on CPU, real weights, end to end:** "The capital of France is" → " Paris" "." " Paris". Dense
  weights packed as VOID Q8 (bytes per forward 109.2 → 58.3 GB, same tokens). Residency planner (−18 % reads at 14 GiB).
  Non-blocking expert fetch S19: decode expert wait −19 %, wall −5.5 %, bit-identical (CPU).
* **One connected VOID path** (VOID LANG → voidc → VZX → VZX-H → engine2 → multi-engine) runs Qwen2.5-0.5B,
  OLMoE-1B-7B and OLMo-1B unmodified with tokens identical to the C runtime (HDL-SIM).

## 3. This phase (external projects, two deliveries)

* Six external projects analysed with licences (MoE-Infinity Apache-2.0, ExpertFlow MIT, S²-MoE MIT, Specter no
  licence → ideas only, StreamEP artifact without its core code). **No code copied; no CUDA / NVSHMEM in VOID.**
* **Speculation:** expert-sparse self-draft with routing capture on real Kimi weights. With 4 of 16 experts (CPU, one
  prompt, 3 positions): 2 of 3 draft tokens equal the reference, top-10 overlap 6–9, route capture 81 % mean.
  Bytes model (ARCH): self-draft re-reads 43 GB of dense weights per draft token, so it **loses** on the 24 GB laptop
  (≤ 0.98×); a RAM-resident drafter needs 1.18–2.09× fewer bytes per token.
* **Streaming expert parallelism:** gains 1.15–1.69× only with weights resident on the engines (ARCH, real routes).
  New RTL `vz_ep_dispatch`: HDL-SIM on real routes, **FORMAL proof** (3 mutants caught), SYNTH-EST 1,542 LUT / 165 FF.
* **Cost-aware prefetch admission:** over-issuing prefetch with a FIFO I/O queue is worse than none (+56 % stall);
  window-bounded admission is never worse (ARCH, real routes). Unit built and tested.
* Expert-history predictors: 22–32 % recall — measured, not adopted.

## 3c. Hardware phase without hardware (2026-12-06)

Everything below is HDL-SIM / FORMAL / SYNTH-EST; nothing ran on an FPGA or silicon.

| Item | Result | Label |
|---|---|---|
| A6 DSA indexer on the engine | n = 4096 positions, 32 heads × 128, top-2048: VPU MV + RELU (new op 22) + VM, then TOPKD (new op 10, `rtl/vz_topk_radix.sv`, exact radix select, ties → lowest index); engine memory bit-exact vs model; scores 2.1e-7 vs float64; selection = C runtime 2048 / 2048; 1,239,096 cycles. Inputs synthetic (Kimi shapes) | HDL-SIM |
| A9 ECC | SECDED codec PROVEN for K = 8 / 32 / 64 (every 1- and 2-bit error; mutation caught; K = 256 TIMEOUT); on every VC-mesh link (parameter, default off): single fault corrected, double fault flagged, nothing lost. SRAM words not yet protected | FORMAL / HDL-SIM / SYNTH-EST |
| A10 TANH op | one microprogram (op 21): ≤ 3e-7 vs float64 (was 8.1e-6); real SiTU on engine2 bit-exact, 2.4e-7 | HDL-SIM |
| R7 real BF16 matrices | Kimi layer-0 `b_proj`, `f_a_proj` on engine2: bit-exact vs model, 0.1–0.3 % vs float64 (int8 activations) | HDL-SIM |
| R9 multi-engine | the same matrices on 3 engines over the 2×2 VC mesh: y and engine-0 memory bit-exact vs single engine | HDL-SIM |
| C3 DFT | full-scan inserted on 6 blocks (51–837 flip-flops): equivalence with scan_en = 0 proven, shift test 0 errors, 2 mutations caught; +1.8 % to +42.5 % generic cells. MBIST / UPF need a PDK | FORMAL / HDL-SIM / SYNTH-EST |
| F8 fp32 | split adder == fp_add PROVEN (mutation caught); pipelined multiplier == fp_mul PROVEN by split proof (z3 product lemma + SAT; the direct proof TIMEOUT at 3195 s is kept) | FORMAL |
| F8 ATTD | attention command sequencer PROVEN for every descriptor and any VPU behaviour (k-induction, 4.5 s); 5 mutants not proven | FORMAL |
| F4 engine2 + TOPKD | engine2 sequencer properties extended to op 10, PROVEN in 7 s; mutation caught | FORMAL |
| A9 scrubbing | `vz_mem_ecc` SCRUB = 1 (write-back + idle patrol): 288 soft errors → 283 scrubbed, 0 uncorrectable reads (518 without scrubbing); +351 cells | HDL-SIM / SYNTH-EST |
| C4 MBIST | March C- controller + SRAM wrapper with BIST port: 300 / 300 injected faults detected (5 kinds), 0 false fails, 10 n + 3 cycles; 98 LUT + 72 FF. Compiled macro needs a PDK | HDL-SIM / SYNTH-EST |
| C3 UPF | power-intent TEMPLATE (always-on mesh, switchable engine domains, isolation); not verified | — |
| F2 retry | QMV OUTS 8 on a smaller configuration: TIMEOUT again (k = 2 induction) | FORMAL |

Still open without hardware: R8 (whole Kimi model in HDL, ~10^10 cycles), the ECC memory inside engine2, whole Kimi
layer on the multi-engine top, F2 / F7 proofs (time out), formal proof of the VPU exp / recip microprograms. Blocked by hardware: FPGA place & route and board run, PDK, SRAM
compiler, tape-out.

## 3a. Latest phase (directive f — 2026-12-06): independent, scalable architecture

* **Resume after interruption** (CPU, tested bit-identical), **dynamic load rebalancing** in software (bit-identical)
  and in RTL (`vz_task_pull.sv`: HDL-SIM on real Kimi routes 2,594 vs 8,960 cycles static with a slow unit; formal
  proof), a **Kimi runtime** that composes the existing engines with monitoring and fault recovery, and a
  **distributed-memory placement map** of the exact Kimi tensors (ARCH: any SSD spill makes a token SSD-bound; the
  whole model in unit memory needs ≈ 1.56 TB).
* **Interconnect v2** (ARCH): barrier tree + dataflow sync + exact KDA split take 1600 units from 1.483 to 1.237 ms
  (efficiency 0.50 → 0.60).
* **Multi-token verify on real weights is NOT exact yet**: the 2nd token's layer-1 MoE output differs by 1.9e-3, which
  flips 2 experts in layer 3; kernels are proven row-independent; cause open. Details:
  `docs/VOID_ZERO_RUNTIME_ARCHITECTURE.md`.

## 3b. Latest phase (directives b, c, d — 2026-12-05 evening)

* **S15 benchmark harness** built (one process per config and round, all metrics); **cost-aware admission wired into
  real Kimi** (bit-identical, tested); **I/O scheduler** (coalesced reads, demand-first priority; identical bytes).
* **Multi-token verify with KDA state rollback** and a **draft engine v0** (exact greedy speculative loop): tested.
* **Self-draft on real weights:** 16-expert control 3 / 3 tokens (noise floor, logit delta ≤ 0.68); 4 experts 2 / 3,
  routing capture 81 %, draft expert bytes −73 % (CPU, one prompt). RAM-resident drafter remains the laptop choice.
* **Execution architecture (X1–X5,** `VOID_ZERO_EXECUTION_ARCHITECTURE.md`**):** shortcut, parallel / dynamic graph
  execution (prototypes, identical results), compute-in-memory model: weight-stationary engines move 162× / 48× less
  data per token at 16 / 64 engines (ARCH); experts must be row-sharded (whole-expert placement 3–20× slower).
* **Multiplicative acceleration ledger** (`VOID_ZERO_MULTIPLICATIVE_ACCELERATION.md`): one baseline — the old
  whole-model token, **897.8 s (CPU)**; current code 843.2 s (1.065×). Laptop ARCH (SSD bandwidth a parameter): the
  network → SSD platform change alone 12.6–22× (not a VOID gain), VOID stages a further 2.1–3.6×, then compute-bound
  at ≈ 19 s per token → ≈ 42–48× in total. **1600× (0.561 s) is NOT reached;** only the weight-stationary ARCH model
  (≈ 12.4 ms at 64 engines, hardware that does not exist) is below it. GPU gap uses PUB numbers only.
* **VOID MASSIVE PARALLEL COMPUTING** (`VOID_MASSIVE_PARALLEL_ARCHITECTURE.md`, `VOID_PARALLEL_BENCHMARKS.md`): the
  Kimi decode token scheduled on 16 / 64 / 256 / 512 / 1600 units (ARCH, exact shapes, real routes). Hierarchical
  interconnect chosen: 73.9 / 18.8 / 5.1 / 2.8 / 1.48 ms per token, 795× over one unit at 1600 (efficiency 0.50;
  communication 8 %, synchronisation 9 %, idle 33 %). Weight-stationary needs 1,478 GB resident (0.92 GB per unit at
  1600). On the 24 GB + SSD laptop more units do not help: 6–21 s per token, storage-bound. Kimi routed experts now
  run through N logical workers in the real executor, bit-identical for 1–1600 workers (CPU).
* I/O A/B on real weights (S26): TPOT −10.0 %, prefill −16.7 %, expert wait 22.9 → 4.5 s, bit-identical (CPU).
* Pending real-weight runs: per-role Q4 sensitivity, verify cost, parallel experts on real weights, X1/X2/X5.

## 4. Open items and known weaknesses (stated)

* Kimi on CPU is slow (minutes per token) because weights stream over the network here; the laptop + SSD run is not
  done. Long context > 2048 positions not run.
* Kimi has not run as one whole-model chain on the RTL (each op class has).
* Formal: QMV OUTS 8 and whole-mesh delivery time out; attention / fp32 datapath verified by simulation only;
  EP dispatch tag ordering simulated, not proven.
* Admission unit and EP dispatch are not yet wired into the executor / multi-engine top.
* Data for the predictor and self-draft results is one prompt: indicative, not final.

## 5. Next steps (measured order)

1. Wire the admission unit into the Kimi executor with a runtime predictor.
2. RAM-resident drafter + multi-token verify with KDA state rollback; prefill (T > 1) kernel path.
3. Per-tensor Q4 / Q8 by measured sensitivity; fixed benchmark harness (S15).
4. Connect `vz_ep_dispatch` to `vz_multi_engine2`.
5. On the laptop and SSD: PackStore of all layers, measured time per token. Then FPGA board bring-up.
