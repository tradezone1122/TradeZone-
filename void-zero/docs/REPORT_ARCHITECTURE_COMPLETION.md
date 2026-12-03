# VOID ZERO — Architecture Completion Report

Status of the eight architecture follow-ups (A1–A8) from `docs/ARCHITECTURE_REVIEW.md`, measured against the gates in
`docs/FINAL_ROADMAP.md`, without changing those gates. All results are **HDL-SIM** (cycle counts, no clock frequency,
not hardware) or **SYNTH-EST** (no timing). States: **DONE** = gate met; **PARTIAL** = some of the gate met, the rest
named; **NOT DONE**; **BLOCKED** = needs something not available here (reason given).

## 1. Matrix

| # | Item | Gate (unchanged) | State | Evidence |
|---|---|---|---|---|
| A1 | SIMD VPU 8–16 fp32 lanes, pipelined fp add / mul | bit-exact vs model; attention cycles per n·D ≤ 1.5 | **DONE** (gate). Pipelined multiplier exists but is **not wired** into the VPU | `vz_vpu_simd.sv`; n·D cost 0.16 (L16) / 0.30 (L8) vs 11.9 scalar, bit-exact (`results/a1a2/attn_cycles.json`); `vz_fmul_pipe.sv` bit-identical to `fp_mul` (`tests/test_rtl_fmul.py`) |
| A2 | Attention QKᵀ / P·V with online softmax streaming | one OLMoE head at n = 1024 bit-exact; K/V never fully resident | **PARTIAL** — n = 1024 (D 128, GQA 4) bit-exact, rel 1.1e-6 vs f64; but `vz_attn2` reads K/V from the engine's local data memory, so K/V **is** resident there; streaming K/V from external memory is **NOT DONE** | `results/a1a2/attn_cycles.json`, `tests/test_rtl_simd.py` |
| A3 | Parallel top-k unit | Kimi routing (E 896, k 16) ≤ 2,000 cycles with identical ids | **NOT DONE** — `vz_moe` still does k sequential scans: 74,703 cycles at Kimi size (ids identical) | H5 results |
| A4 | 256/512-bit DMA, several outstanding bursts, double-buffered tile memories | AXI formal re-proven; ≥ 32 B/cycle in HDL-SIM | **PARTIAL** — outstanding bursts DONE (`vz_dma_mo`, OUTS 4, formally PROVEN, 3.9× at 100-cycle latency); its data path is still **32-bit** (≈ 2.1 B/cycle) → **gate not met**. The QMV unit's 256-bit weight port reaches 15.7 B/cycle (0.49 beats/cycle) in the OLMoE layer → **gate not met**. Double-buffered tile memories: **NOT DONE** | `results/a_items/dma_mo_results.json`, `results/a5/olmoe_layer.json`, REPORT_FORMAL_VERIFICATION.md |
| A5 | VZX-H v2: QMV / DMA / WAIT / LOOP, 48-bit external addresses | full OLMoE layer program in HDL-SIM bit-exact vs C runtime | **DONE** with one wording note: bit-exact vs the RTL's model; vs the C runtime rel ≤ 1.6e-7 (fp32 operation order, explained); experts identical | REPORT_RTL_INTEGRATION.md §2; `docs/ISA_SPEC.md` §7 |
| A6 | Mesh with 2 virtual channels | request/response traffic deadlock-free (formal + random tests) | **PARTIAL** — `vz_mesh_router_vc` random tests pass and show class isolation (class 1 delivered with class 0 blocked: 2,255 vs 0 flits); **no formal proof** of the VC router and it is **not used** by `vz_mesh` | `results/a_items/noc_vc_results.json` |
| A7 | MXFP4 / FP8 decode front-end to the int8 MAC, BF16 activations | bit-exact vs the `VZ_DT_MXFP4` CPU kernel | **PARTIAL** — decoder `vz_fmt_dec` exhaustive, 0 mismatches vs ml_dtypes and the C MXFP4 table (70,144 codes); **not wired** into the QMV / MAC datapath | `results/a_items/fmt_dec_results.json` |
| A8 | ASIC preparation: SRAM macros, DFT, UPF, CDC | needs PDK / memory compiler | **BLOCKED (B7)** for macros, scan insertion, UPF and STA; what can be done without a PDK (SRAM inventory, reset / clock audit, UPF sketch marked unverified) is in REPORT_ASIC_READINESS.md | REPORT_ASIC_READINESS.md |

## 2. Address width (A5)
VZX-H v2 (`docs/ISA_SPEC.md` §7): external (AXI) addresses are 48-bit in the QMV and DMA descriptors; local data-memory
addresses are `AW` bits (parameter); v1 16-bit programs still decode. Errors on crossing a 64 KB page in a DMA
descriptor, or a descriptor beyond memory, halt with a code (tested, and the halt is proved for any unit behaviour).

## 3. Bugs found while completing the A-items (all fixed, with regression tests)
1. **`vz_qmv_unit` burst length wrap** — at 512·n remaining beats ARLEN became 255 (4 KB crossing, hang). Found by the
   full OLMoE layer run. Test: `TestQmvUnit.test_long_burst_stream` (hangs on the old RTL).
2. **`vz_vpu_simd` error acknowledge** — `err_clr` under stall left `done_err` with code 0. Found by the formal proof.
3. **`vz_dma_mo`** — a new burst was raised in the cycle an error beat arrived. Found by the formal proof.
4. **`vz_mesh_router_vc` area** — 32-bit modulo / variable multiplies in the arbiter: 162,486 LUT + 50 DSP → 7,681 LUT, 0 DSP. Found by the synthesis estimate; tests re-run PASS.

## 4. What remains (next steps, in order)
1. Wire `vz_dma_mo` into `vz_engine2` and widen it to 256 bit; double-buffer the QMV tile memories; analyse why the
   QMV port is only half used (A4 gate ≥ 32 B/cycle).
2. Wire `vz_fmt_dec` into the QMV path (A7 gate vs `VZ_DT_MXFP4`).
3. Parallel top-k (A3).
4. K/V streaming over AXI for attention (A2).
5. Formal proof of the VC router; use it in `vz_mesh` (A6).
6. Pipelined fp units in the VPU (A1 completion, needed for frequency).
7. A8 once a PDK exists (B7).
