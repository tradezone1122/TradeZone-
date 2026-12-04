# VOID ZERO — Remaining Work

Every open item, classified. Classes: **can be done here** (software / RTL / simulation / formal work, no new resources)
· **needs a decision** (from the project owner) · **needs hardware** (board, GPU, power meter, SSD) · **needs files** (not
available in this environment) · **needs ASIC resources**. Blocker numbers B1–B7 are those of `docs/FINAL_BLOCKERS.md`.

## 0. Status update 2026-12-04 (Chief-Architect phase)
| # | State now | Where |
|---|---|---|
| R1 | **still open — waits for decision D2**; non-conflicting work done (MX weight-image packer, option-(a) reference, measured data) | `docs/VOID_ZERO_D2_MXFP4_DECISION.md` |
| R2 | **met for the QMV weight path** by a different route than planned: 512-bit weight port, 8 meta entries per tile write, same-cycle beat-buffer refill, 8 outstanding bursts → 42.9 / 42.5 B/cycle (HDL-SIM, latency 0 / 100). Still open: 256-bit general DMA, tile-memory double buffering | `docs/VOID_ZERO_FULL_MODEL_ENGINE.md` §4 |
| R3 | **done** — fused sigmoid pipeline in `vz_moe` (`FSIG` / `MFS`): 1,050 cycles total | `tests/test_rtl_topk.py` |
| R4 | **done for one head** with existing commands (`tools/vz_a2_stream.py`, no ATTD change); translator emission for long contexts still open | `tests/test_rtl_a2_stream.py` |
| R5 | **multiplier done** (`FP` / `VFP`); the pipelined adder is not wired (it would change every reduction's timing; not needed by the A1 gate) | `tests/test_rtl_simd.py` |
| R6 | **done beyond the item**: whole Qwen2.5-0.5B and OLMoE-1B-7B (all layers, LM head, decode positions) — prefill T > 1 still open; OLMo-1B open (CLIP command, LayerNorm translation, QACT_AW 8) | `docs/VOID_ZERO_FULL_MODEL_ENGINE.md` |
| R7 | open | — |
| R8 | open | — |
| R9 | open; per-router proofs at all 9 positions of the 3×3 VC mesh run this phase (`REPORT_FORMAL_VERIFICATION.md` §2.4) | — |
| R10 | open | — |
| new R11 | OLMo-1B on the engine: an element-wise clamp VPU command (VZX-H extension, needs compatibility tests), weight-less LayerNorm in `tools/vz_vzx2h2.py`, QACT_AW 8 build | `docs/VOID_ZERO_FULL_MODEL_ENGINE.md` §3 |
| new R12 | formal proof of the QMV unit itself (the engine2 proof abstracts it) incl. the new BYP refill path | — |

## 0b. Status update 2026-12-04 (Q phase)
| # | State now | Where |
|---|---|---|
| R1 | **still open — waits for decision D2**; trade-off table added (area, accuracy, format, effort for (a), (b) and two further options); nothing chosen | `docs/VOID_ZERO_D2_MXFP4_DECISION.md` §6 |
| R2 | 256-bit general DMA **done** (`vz_dma_w`, DDW 64-512 in engine2, PROVEN at 64 / 256); tile double buffering still open | `tests/test_rtl_dma_w.py` |
| R6 | **OLMo-1B done** (whole model, 5 positions, PASS); prefill T > 1 still open | `docs/VOID_ZERO_FULL_MODEL_ENGINE.md` |
| R7 | **done (first version)**: multi-engine top on the VC mesh + tensor-parallel scheduler; OLMoE layer on 3 engines bit-exact, 1.87×. Open: expert-parallel placement, multi-word data flits / multicast, resident programs, host bridge | `docs/VOID_ZERO_MULTI_ENGINE.md` |
| R8 | **done**: top-k queue PROVEN (sorted prefix, ties by lower id, nothing dropped beats a kept key; 54 s; mutation caught); FSIG = 1 path not covered | `rtl/formal/fv_moe_topk.ys` |
| R9 | **structural CDG analysis done** (acyclic 2×2 … 16×16, negative controls cyclic) + per-router bounded wait **PROVEN**; whole-mesh delivery BMC **BLOCKED** (solver memory; no SMT solver) | `REPORT_FORMAL_VERIFICATION.md` §2.7 |
| R10 | open | — |
| R11 | **done** (CLIP op 20, LayerNorm translation, Q8 split layout) | `docs/VZXH_COMPAT_CLIP.md` |
| R12 | **done** (QMV unit PROVEN in 3 configurations incl. 512-bit / 8-matrix; OUTS 8 TIMEOUT) | `REPORT_FORMAL_VERIFICATION.md` §2.6 |
| new R13 | whole-engine synthesis estimate: Yosys out of memory here (≥ 7.5 GB) | `docs/REPORT_FPGA_READINESS.md` §6 |

## 1. Can be done here (ordered by value)

| # | Item | What exactly | Why not done in this session |
|---|---|---|---|
| R1 | A7 completion: MXFP4 in the QMV unit | epilogue for two E8M0 scales per 64-group (`y += (dot_lo·2^(e0−128) + dot_hi·2^(e1−128))·sx`), a `fmt` flag in the QMVD descriptor, MX weight image (codes repacked from the VZM layout — adjacent pairs per byte — to the lane layout, + E8M0 bytes), reference in `tools/vz_a5.py`. **Gate conflict found:** the CPU kernel `VZ_DT_MXFP4` (`src/vz_qgemm.c` matmul_mxfp4) multiplies by **fp32 activations without quantisation**, while the engine's MAC path uses int8-quantised activations, so "bit-exact vs `VZ_DT_MXFP4`" is unreachable through the int8 MAC; it needs either an fp32-activation MX datapath or a changed gate (decision D2) | lane built and verified (`rtl/vz_mx_lane.sv`); the gate conflict needs a decision first |
| R2 | A4 gate (≥ 32 B/cycle) | second write port into the tile banks (meta arrives 8 entries per beat but the tile writes one per cycle → the port idles 7/8 of the meta phase) and double-buffered tile memories so fetch of pass i+1 overlaps compute of pass i; 256-bit local DMA port | design analysed (`docs/VOID_ZERO_HARDWARE_READINESS.md` §3); a tile memory restructure plus re-verification of the A5 and E2E runs |
| R3 | A3 total gate | ROUTE spends 2,908 of 3,867 cycles in the VPU computing sigmoid + bias over 896 logits; fusing the score computation into the streaming top-k (score per logit as it streams) or a wider VPU would bring the total under 2,000 | selection part (959) already meets the gate |
| R4 | A2 K/V streaming | ATTD over K/V chunks fetched by DMA with the online-softmax state carried between chunks (running max, sum, accumulator) | needs an ATTD state-carry mode and a translator change |
| R5 | A1 pipelined fp32 in the VPU | replace the single-cycle `fp_mul` / `fp_add` in `vz_vpu_simd` by `vz_fmul_pipe` / `vz_fadd_pipe` with valid tracking; re-run every VPU / engine test | changes every VPU microcode timing; frequency benefit can only be measured after P&R (B1) |
| R6 | E2E coverage | translate embedding + all 16 layers + LM head (needs AW > 18 or weight streaming of the embedding), prefill T > 1 | one layer proves the path; the full model is ~16× the simulation time |
| R7 | Multi-tile engine | engine2 instances on `vz_mesh_vc` with expert-parallel placement (ARCH-SIM S2 exists) | no multi-engine RTL top yet |
| R8 | Formal: top-k queue | k-induction of the sorted-queue invariant in `vz_moe` (PTOPK) | tested (ties, NaN, ±0, k = 1, k = E), not proved |
| R9 | Formal: whole-mesh VC deadlock freedom | the router properties are per router; a mesh-level liveness proof (bounded) | k-induction of a 2×2 mesh is the next step |
| R10 | Engine error / reliability | parity on local memories, an error-injection test | design only |

## 2. Needs a decision
| # | Decision | Options |
|---|---|---|
| D1 | Target board class (B2) | mid-range UltraScale+ for one tile (R1 of `docs/H1_BOARD_REQUIREMENTS.md`) vs. HBM part for weight streaming |
| D2 | MXFP4 in silicon (R1) | (a) int8-activation MX path (reuses the MAC; gate becomes "bit-exact vs a reference with int8 activations", accuracy measured against `VZ_DT_MXFP4`), or (b) fp32-activation MX datapath (bit-exact vs `VZ_DT_MXFP4`; far more area). The gate in `docs/FINAL_ROADMAP.md` is **not** changed without this decision |
| D3 | Patent review | supply US 2023/0118662 A1 (the PDF) and decide whether a patent attorney is engaged (`docs/VOID_ZERO_PATENT_REVIEW.md`) |

## 3. Needs hardware or files (cannot be finished here)
| Blocker | Needed for |
|---|---|
| **B1** FPGA board + vendor tools | place & route, timing / frequency, bitstream, the first board run, FPGA backend on hardware |
| **B2** verified board documents | board wrapper, constraints (`fpga/*.template` fields) |
| **B3** Kimi K3.1 checkpoint (≈ 1.56 TB) | running Kimi — **never claimed** |
| **B4** NVIDIA GPU | measured comparison (the harness exists; its GPU path is BLOCKED) |
| **B5** power measurement | energy / perf-per-watt |
| **B6** 5 TB external SSD | 5 TB acceptance test |
| **B7** PDK, SRAM compiler, EDA licences | A8: macros, DFT / scan, BIST, UPF, CDC sign-off, STA, any ASIC claim |
| patent PDF | `docs/VOID_ZERO_PATENT_REVIEW.md` (BLOCKED) |
