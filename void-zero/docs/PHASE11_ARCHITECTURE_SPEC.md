# PHASE 11 — VOID Compute Architecture Specification (v0.2)

> Status legend: **IMPLEMENTED** (software, tested) · **SIMULATED** (modelled in `tools/void_sim`) · **DESIGN** (not built).
> No VOID hardware exists; nothing here is a measured hardware result.

## 1. Layers of the architecture
| Layer | Component | Status |
|---|---|---|
| Language | VOID LANG v0 (+ `prefetch_hint`, VZX v1) | IMPLEMENTED |
| Compiler / IR | voidc: lexer → parser → types → VOID IR → fuse / dce / placement / exactness → register allocation → VZX | IMPLEMENTED |
| ISA | VOID ISA v0 (12 tensor opcodes) + v1 (`VPF`) | IMPLEMENTED |
| Runtime | `vz_rt.c`: CPU reference backend, NDP emulated backend, streaming weights (engine), engine paged KV, trace | IMPLEMENTED |
| Compute engine | tiles (bank + QMV array + vector unit), attention units, reduction unit, NoC, DMA | SIMULATED |
| Physical hardware | FPGA prototype, custom silicon | DESIGN |

## 2. Hardware units (modelled in `tools/void_sim/sim.py`)
| Unit | Function | Parameters (per preset) |
|---|---|---|
| Weight bank | holds a slice of the model (weight-stationary) | capacity MB, read bytes/cycle |
| QMV array | INT4×INT8 → INT32 per 64-group, FP32 scale, one row per lane (no cross-lane reduction → deterministic) | lanes, MAC/lane/cycle, F32 MAC rate |
| Vector unit | norm, RoPE, SiLU, softmax/top-k, residual, bias | FP32 ops/cycle |
| Attention unit | q·K, softmax, ·V over local KV (F32 or INT8) | MAC/cycle, KV bytes/cycle |
| Reduction unit | `reduce ordered` of expert outputs (fixed (expert, token) order) | via vector rate + NoC |
| NoC | activation broadcast (int8 + scales), result gather, dispatch packets | bytes/cycle/link, hop latency |
| DMA | streams non-resident weights from external memory/storage; runs ahead using the known schedule | bytes/cycle |
| Decoder/scheduler | executes VZX; one completion token per dispatch | issue cycles, sync cycles |

## 3. Hardware-neutral backend interface (IMPLEMENTED in `src/vz_rt.h`)
- `vz_rt_backend_info(backend, name, caps, available)`: every backend declares the opcodes it executes natively
  (bit per opcode) and whether a device is present. CPU = all opcodes; NDP = `VDSP` (needs its device process);
  FPGA = `VQMV`+`VDSP` planned, **not available** (`vz_rt_set_backend` refuses with the reason).
- Execution rule: an instruction runs on the selected backend if it declares the capability, else on the CPU reference;
  any backend error falls back to the CPU reference for that instruction (already the case for NDP).
- The same `.vzx` runs on every backend; correctness is the CPU reference (bit-exact tests reused unchanged).
- Future FPGA / VOID-hardware backends implement: weight placement (from the VZM table), `VQMV` and `VDSP` (region
  execution with ordered reduction), and later the whole program (decoder on the device).

## 4. VOID ISA v1 requirements (separate from v0; VZX version field)
| Requirement | Status |
|---|---|
| v1 runtime runs every v0 program unchanged; v1 opcodes rejected inside v0 files | IMPLEMENTED (`VPF`, tests) |
| `VPF layer, x` — prefetch hint (pre-gating) | IMPLEMENTED (v1) |
| `VDMA` explicit weight/tensor transfer between memory levels | DESIGN |
| `VQMVG` grouped multi-expert matmul (gate+up of all selected experts in one instruction) | DESIGN |
| `VSYNC/VWAIT` completion tokens | DESIGN (modelled as sync cycles) |
| `VATTP` attention on paged / INT8 KV as an explicit instruction mode | runtime already uses the engine's paged KV (`vz_rt_set_kv_mode`); ISA flag DESIGN |
| Placement directives (bank/tile ids) emitted by the compiler | DESIGN |

## 5. Architectural bottleneck analysis
Evidence column: **M** = measured on this CPU, **S** = simulated (this phase), **D** = derived from model shapes.

| # | Bottleneck | Current evidence | Proposed solution | Hardware needed | Expected benefit | Risks | How to measure |
|---|---|---|---|---|---|---|---|
| 1 | **Weight bandwidth** | M: decode needs 722 MB/token (OLMoE), 1.63 MAC/byte; CPU reaches 12–20 GB/s per GEMV. S: bank bandwidth limits 91–98% of time; ×2 bandwidth → 1.4–1.85× | compute next to banks (weight-stationary), many banks in parallel | HBM-PIM / stacked DRAM with logic, or FPGA with HBM as first step | decode time ∝ 1/aggregate internal bandwidth | memory technology access, cost | bytes/token and tok/s on the device; bank utilization counters |
| 2 | **Memory capacity / locality** | S: PIM point ×0.56 when capacity ÷4 (weights spill to DMA) | enough on-chip capacity for the active model; planner keeps hot experts resident; storage only as backing | larger stacked memory; planner (IMPLEMENTED in software) | avoid DMA-bound execution | capacity cost per GB | DMA bytes/token, hit rate |
| 3 | **Expert dispatch utilization** | S: 66% idle tile-cycles for OLMoE on 128 tiles (8 active experts, 16 groups) | split each expert over more tiles (group = tiles/top_k adaptive to batch), or batch several tokens/requests per dispatch | NoC with multicast; scheduler | ~2× utilization at same bandwidth (S, to be verified) | NoC contention, more partial sums | per-tile busy counters |
| 4 | **Compute utilization** | M: Q4 GEMV at T=1 uses ~25% of CPU compute; S: lanes ×2 → no gain | size QMV arrays to the bank bandwidth (balance), not to peak TOPS | INT4×INT8 MAC arrays | area/energy saved, not speed | under-provisioning if workloads change (prefill) | MAC utilization counters |
| 5 | **Data movement (activations)** | M: NDP interface 16.5 KB/layer/token vs 28 MB weights (1700× less) | move activations, not weights; int8 activations on the NoC | NoC | interface bandwidth becomes negligible | latency of many small packets | NoC bytes/token |
| 6 | **KV movement** | M: KV 16 KB/layer/position F32; INT8 KV 4× smaller, ppl +0.3% (OLMoE) / +3.9% (Qwen) | KV next to attention units; INT8 only where quality allows | attention units with local SRAM/DRAM | long context without bandwidth blow-up | quality loss (model-dependent, measured) | ppl + KV bytes/token at 4K |
| 7 | **Parallel execution / scheduling** | M: element-wise ops were latency-bound (fixed in 10D, 4–5×); S: issue+sync ≈1% | tensor-level ISA (few instructions/token), event-driven dispatch | decoder/scheduler | keeps overhead ~1% | serialization at reductions | trace-based cycle accounting |
| 8 | **Synchronization** | S: one token per dispatch, ≈1% | completion tokens, no global barriers | sync network | — | deadlock bugs | simulation + RTL assertions |
| 9 | **Precision / quantization** | M: Q4G64 ppl 19.83 vs GGUF q4_0 19.14 (OLMoE); INT8 KV model-dependent | better 4-bit formats (k-quants / group 32) in the compiler-converter; exact FP32 accumulation kept | none (format) | quality parity with GPU stacks | larger scales metadata | ppl on identical tokens |
| 10 | **Energy** | none measured (no RAPL in the VM, no device) | fewer DRAM bit-movements (Horowitz: ~640 pJ per 32-bit DRAM read vs ~1–4 pJ per op) | any real device + power meters | energy/token advantage is the most plausible win | unverified until measured | joules/token on device vs GPU (docs/14) |

## 6. Path to hardware validation
1. RTL of one tile (QMV array + bank interface) verified against `vz_matmul` bit-for-bit on random and real weights.
2. FPGA backend (`VZ_BK_FPGA`) executing `VQMV`, then `VDSP`, with the existing model tests unchanged.
3. Calibrate the simulator's FPGA preset with the measured FPGA numbers; re-run the bottleneck sweep.
4. Only then: NVIDIA comparison on the same workloads (docs/14).
