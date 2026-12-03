# VOID ZERO — Integration Status (20 layers)

How far each layer of the stack is built, connected to its neighbours, and verified. Evidence labels (never mixed):
**CPU** = measured on this machine's CPU · **ARCH-SIM** = architecture simulator (`tools/vz_sim*`) · **HDL-SIM** =
RTL simulation, Icarus / Verilator, cycle counts only · **FORMAL** = Yosys SAT k-induction, PROVEN / FAILED ·
**SYNTH-EST** = Yosys generic synthesis cell counts, no timing · **FPGA** / **ASIC** = never run here (no board, no
PDK). No clock frequency, power or tokens/s on hardware is claimed anywhere.

States: **INTEGRATED** (built, connected to its neighbours in a running path, tested) · **BUILT** (built and tested on
its own, not yet in the end-to-end path) · **PARTIAL** · **NOT DONE** · **BLOCKED** (reason given).

## 1. The integrated end-to-end path (new in this session)

```
VOID LANG  lang/olmoe.void  (functions attention_block, moe — unchanged source)
  → voidc  tools/voidc: lexer → parser → IR (ir.py) → passes (passes.py) → codegen      22 VZX instructions
  → VZX    binary (tools/voidc/vzx.py; format unchanged)
  → vz_vzx2h2  tools/vz_vzx2h2.py: VZX → VZX-H v2 program + descriptors + external weight image (generated, not
               hand-written)                                                            132–136 engine instructions
  → engine2 rtl/vz_engine2.sv (HDL-SIM, Verilator): sequencer → SIMD VPU (NORM, MAP, RoPE, MV) → QMV unit (Q4 weights
            streamed over AXI4, 256-bit, 4 outstanding) → attention engine (ATTD, KV cache) → MoE ROUTE (parallel top-k)
            → 8 expert regions (QMVD with expert index from the ROUTE ids) → COMB → multi-outstanding DMA (router matrix)
  → output  hidden state after OLMoE-1B-7B layer 3, 3 decode positions
```

Test: `tests/test_e2e_hw_path.py`; result `results/e2e_hw/e2e_hw_path.json`.

| Position | Engine instr. | Cycles (HDL-SIM) | QMV cycles | Bit-exact vs device model | rel vs C runtime (same VZX) | rel vs C full model |
|---|---|---|---|---|---|---|
| 0 | 136 | 2,582,851 | 2,394,800 | yes | 1.43e-7 | 1.43e-7 |
| 1 | 132 | 2,451,983 | 2,394,800 | yes | 1.59e-7 | 1.59e-7 |
| 2 | 132 | 2,452,255 | 2,394,800 | yes | 1.23e-7 | 1.23e-7 |

The rel ≈ 1e-7 difference against the C runtime is fp32 operation order (the engine's tree reductions vs the CPU's
loops), the same as the hand-written A5 program; expert ids are identical. **What the path does not include:**
embedding / LM head (only one decoder layer is translated), prefill (T > 1), the NoC (the engine is one tile), and a
real FPGA. A bug found by this test (a DSP region whose input and output share a register read its input from the
output slot) was fixed in the translator before the test passed.

## 2. Layer table

| # | Layer | Implementation | State | Evidence |
|---|---|---|---|---|
| 1 | Language | VOID LANG (`lang/*.void`: OLMoE, OLMo, Qwen2, expert) | INTEGRATED | `tests/test_voidc.py`, `test_void_*`; E2E §1 |
| 2 | Compiler | `tools/voidc` (lexer, parser, passes: fusion, DCE, placement, exactness, liveness) | INTEGRATED | `tests/test_voidc.py`; E2E §1 |
| 3 | IR | `tools/voidc/ir.py` SSA values + dispatch regions | INTEGRATED | `--emit-ir`; E2E §1 |
| 4 | ISA | VZX v1 (CPU / NDP runtime), VZX-H v1 / v2 (engine), `docs/ISA_SPEC.md` | INTEGRATED | `tests/test_void_isa.py`, `test_rtl_engine.py`, `test_rtl_a5.py` |
| 5 | Binary formats | VZM (weights), VZX (programs) — **unchanged** this session; VZX-H generated in memory | INTEGRATED | `tests/test_security.py` (loader fuzz) |
| 6 | Runtime | C runtime `src/vz_rt.c` (CPU, NDP device, MOCK FPGA backend), Python `tools/vz_lib.py` | INTEGRATED (CPU) | full OLMoE / Qwen / OLMo runs, CPU |
| 7 | Sequencer | `rtl/vz_engine2.sv` (ops END, VPU, NORM, ROUTE, ATT, COMB, ATTD, QMVD, DMAD, VPUD) | INTEGRATED (HDL-SIM) | E2E §1; FORMAL engine2 sequencer PROVEN |
| 8 | VPU | `rtl/vz_vpu_simd.sv`, 16 fp32 lanes | INTEGRATED (HDL-SIM) | `tests/test_rtl_simd.py`; FORMAL control PROVEN |
| 9 | QMV / MAC | `rtl/vz_qmv_unit.sv` + `vz_tile` + bit-plane lanes (Q4, Q8) | INTEGRATED (HDL-SIM) | E2E §1; FORMAL lanes PROVEN (compositional) |
| 10 | Attention | ATT / ATTD (`rtl/vz_attn2.sv` in engine2), online softmax, GQA | INTEGRATED; K/V streaming from external memory **NOT DONE** (A2) | `tests/test_rtl_simd.py`, E2E §1 |
| 11 | MoE | ROUTE (softmax / sigmoid + bias, PTOPK parallel top-k), DSP regions, COMB | INTEGRATED | `tests/test_rtl_topk.py`, E2E §1 |
| 12 | Precision | fp32, Q4G64, Q8, MXFP4 (CPU kernel), BF16 / FP8 / MXFP4 decoder RTL, MXFP4 integer lane | PARTIAL — MXFP4 lane not in the QMV epilogue (A7) | `test_mxfp4.py`, `test_rtl_fmt.py`, `test_rtl_mx_lane.py` |
| 13 | Memory | residency manager, storage streaming, paged KV (F32 / INT8) — CPU; engine local memory 2^AW words | INTEGRATED (CPU); engine memory = simulation array | `test_void_stream.py`, `test_void_kv.py`, `test_storage_safety.py` |
| 14 | DMA | `rtl/vz_dma_mo.sv` (4 outstanding bursts, 4 KB rule) inside engine2 | INTEGRATED; 32-bit local port, ≥ 32 B/cycle gate **not met** (A4) | `test_rtl_a5.py::test_dma_multi_outstanding_in_engine`; FORMAL PROVEN |
| 15 | NoC | ring (`vz_noc_ring`), mesh (`vz_mesh`), VC mesh (`vz_mesh_vc`, new) | BUILT — not connected to engine2 (single tile) | `test_rtl_engine.py` (mesh), `test_rtl_mesh_vc.py`; FORMAL router |
| 16 | Cache | no hardware cache; software: expert / layer residency cache, KV cache | software only | `test_void_prefetch.py`, `test_void_kv.py` |
| 17 | Scheduling | runtime threads, expert prefetch (VPF), expert-parallel simulator, multi-device runtime | INTEGRATED (CPU / ARCH-SIM) | `test_void_parallel.py`, `test_cluster.py`, `test_void_sim.py` |
| 18 | Compression | Q4 AWQ / GPTQ quantisation, INT8 KV | INTEGRATED (CPU) | `test_quant_awq.py`, `test_quant_gptq.py` |
| 19 | Reliability | loader fuzzing, bounds checks, engine error codes (geometry, alignment, AXI, DECERR), formal proofs | INTEGRATED | `test_security.py`, FORMAL results |
| 20 | HW integration | `rtl/vz_axi_tile.sv` board-level top (tile only), FPGA flow templates | PARTIAL — no engine2 board wrapper; **FPGA / ASIC BLOCKED (B1, B2, B7)** | `docs/VOID_ZERO_HARDWARE_READINESS.md` |

## 3. A1–A8 status after this session

| Item | Gate (unchanged, `docs/FINAL_ROADMAP.md`) | State | Change this session |
|---|---|---|---|
| A1 pipelined fp units | pipelined multiplier wired into the VPU | **NOT DONE** — `vz_fmul_pipe` exists, bit-identical, not wired | none |
| A2 K/V streaming | K/V never fully resident | **NOT DONE** | none |
| A3 parallel top-k | Kimi routing (E 896, k 16) ≤ 2,000 cycles, identical ids | **PARTIAL** — selection 959 cycles (met); total ROUTE 3,867 cycles incl. 2,908 VPU cycles for sigmoid/bias (not met) | **new**: streaming sorted-queue top-k in `vz_moe` (was 74,703 cycles) |
| A4 DMA | AXI formal re-proven; ≥ 32 B/cycle | **PARTIAL** — `vz_dma_mo` wired into engine2 and PROVEN; 2,048 words at latency 100: 3,842 cycles vs 14,848 lower bound for one outstanding; local port 32-bit → gate not met | **new**: wiring + test |
| A5 OLMoE layer | bit-exact program in HDL-SIM | **DONE** (and now also generated from VOID LANG, §1) | **new**: E2E path |
| A6 VC mesh | formal + random tests, mesh uses VCs | **DONE** pending the formal results in `results/a_items/formal/` (see FINAL_REGRESSION) | **new**: `vz_mesh_vc`, mesh tests, router properties |
| A7 MXFP4 into QMV | bit-exact vs `VZ_DT_MXFP4` CPU kernel | **PARTIAL** — integer MX lane built, simulated, formally checked per element; E8M0 epilogue and unit wiring **not done**; gate conflict (CPU kernel uses fp32 activations) needs decision D2 | **new**: `vz_mx_lane` |
| A8 ASIC prep | PDK / macros / DFT / UPF / CDC | **BLOCKED (B7)** — inventory and audits in `docs/REPORT_ASIC_READINESS.md` | none |
