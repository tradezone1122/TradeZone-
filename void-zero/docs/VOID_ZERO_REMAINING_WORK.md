# VOID ZERO — Remaining Work

Every open item, classified. Classes: **can be done here** (software / RTL / simulation / formal work, no new resources)
· **needs a decision** (from the project owner) · **needs hardware** (board, GPU, power meter, SSD) · **needs files** (not
available in this environment) · **needs ASIC resources**. Blocker numbers B1–B7 are those of `docs/FINAL_BLOCKERS.md`.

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
