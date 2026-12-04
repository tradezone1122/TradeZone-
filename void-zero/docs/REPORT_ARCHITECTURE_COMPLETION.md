# VOID ZERO — Architecture Completion Report

Status of the eight architecture follow-ups (A1–A8) from `docs/ARCHITECTURE_REVIEW.md`, measured against the gates in
`docs/FINAL_ROADMAP.md`, without changing those gates. All results are **HDL-SIM** (cycle counts, no clock frequency,
not hardware) or **SYNTH-EST** (no timing). States: **DONE** = gate met; **PARTIAL** = some of the gate met, the rest
named; **NOT DONE**; **BLOCKED** = needs something not available here (reason given).

## 1. Matrix (updated 2026-12-04, end of the Chief-Architect phase; previous states in git history)

New options are **engine2 build parameters, default off**, so every earlier result still reproduces; each is tested
bit-exact against the device model with the option on.

| # | Item | Gate (unchanged) | State | Evidence |
|---|---|---|---|---|
| A1 | SIMD VPU 8–16 fp32 lanes, pipelined fp add / mul | bit-exact vs model; attention cycles per n·D ≤ 1.5 | **DONE** — gate met earlier (n·D 0.16 at L16); now the pipelined multiplier **is wired**: `vz_vpu_simd` `FP = 1` (engine2 `VFP`) runs every microcode FMUL on per-lane `vz_fmul_pipe`; bit-exact, cycles = model (FMUL 4 cycles); frequency effect needs P&R (not claimed) | `tests/test_rtl_simd.py` (FP = 1 at L16, and L8 with 25 % stalls) |
| A2 | Attention with online softmax streaming | one OLMoE head at n = 1024 bit-exact; K/V never fully resident | **DONE** — `tools/vz_a2_stream.py`: K/V chunks DMA'd from the AXI image, running max / sum / output carried between chunks; data memory 131,072 words, K + V 262,144, 32,768 resident; bit-exact vs model, 2.3e-7 vs f64; DMA (32-bit port) is 92 % of the cycles | `tests/test_rtl_a2_stream.py`, `results/a_items/a2_stream_results.json` |
| A3 | Parallel top-k unit | Kimi routing (E 896, k 16) ≤ 2,000 cycles with identical ids | **DONE** — streaming top-k (selection 959 cycles) + fused sigmoid pipeline (`vz_moe` `FSIG`, engine2 `MFS`): **1,050 cycles total** (was 3,867), ids / weights identical, bit-exact vs model incl. ties / NaN / ±inf | `tests/test_rtl_topk.py`, `results/a_items/topk_results.json` |
| A4 | Wide DMA, outstanding bursts, double buffering | AXI formal re-proven; ≥ 32 B/cycle in HDL-SIM | **DONE for the QMV weight path** — 512-bit port (`QWDW`), 8-entry meta writes (`QMW`), beat buffers refilled in the draining cycle, 8 outstanding bursts (`QOUTS`): one Qwen2.5-0.5B token **42.9 B/cycle** (latency 0) / **42.5 B/cycle** (testbench latency 100) on the QMV phases, bit-exact. **Open:** the general DMA (`vz_dma_mo`) is still 32-bit; tile-memory double buffering (fetch of block b+1 during compute of b) not built; the QMV unit has no formal proof of its own (the engine2 proof treats it as arbitrary) | `docs/VOID_ZERO_FULL_MODEL_ENGINE.md` §4, `tests/test_rtl_a5.py` `TestQmvWideMeta`, engine2 formal |
| A5 | VZX-H v2, external addresses | full OLMoE layer bit-exact | **DONE**; extended: whole models run (Qwen2.5-0.5B 24 layers, OLMoE-1B-7B 16 layers) | `docs/VOID_ZERO_FULL_MODEL_ENGINE.md` |
| A6 | Mesh with 2 virtual channels | request/response deadlock-free (formal + random tests) | **PARTIAL** — `vz_mesh_vc` random tests (class isolation); router properties (no loss / duplication, FIFO bounds, XY port, VC kept) **PROVEN** at all 9 positions of a 3×3 mesh (FW 10, DA 1, V 2; full parameters FW 12 / DA 2 TIMEOUT). Mesh-level deadlock freedom is the XY-routing + per-class VC argument, **not** a mesh-level proof. **Not connected to the engines** (multi-engine not built) | `rtl/formal/run_formal_mesh_vc.sh`, `results/a_items/formal/formal_mesh_router_vc_*.txt` |
| A7 | MXFP4 / FP8 decode into the MAC path | bit-exact vs `VZ_DT_MXFP4` | **PARTIAL — decision D2 open**: lane (formal 64/64), decoder, MX weight-image packer + option-(a) reference done; epilogue **not** built because the gate is unreachable through the int8 MAC; measured data and options in `docs/VOID_ZERO_D2_MXFP4_DECISION.md`; gate not changed | `tests/test_mx_pack_d2.py`, `results/a_items/d2_mx_analysis.json` |
| A8 | ASIC preparation | needs PDK / memory compiler | **BLOCKED (B7)**; documentation only, see `REPORT_ASIC_READINESS.md` | — |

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

5. **QMV beat-buffer bubble (performance)** — the 512-bit path first ran at almost the 256-bit speed because the
   code / meta beat buffer blocked the R channel for one cycle after every beat (`rready = !cbv`). Fixed with a
   same-cycle refill (`c_drain` / `m_drain`); the original configuration keeps its exact cycle counts.
6. **Translator, found by the full-model runs** — OLMoE compact layout re-allocated the y-slots per DSP; DMAD chunks
   crossed a 64 K-word boundary (error 14); images ≥ 2 GB were unreadable by the testbench (32-bit `$ftell`). All fixed
   with tests (`test_dmad_image_beyond_2gb`, the full-model runs).

## 4. What remains (next steps, in order)
1. Decision D2, then the MX epilogue (A7).
2. Wide (256 / 512-bit) general DMA and DMA / compute overlap (A2 streaming is DMA-bound; KV in external memory).
3. Tile-memory double buffering in the QMV unit (overlap weight fetch of the next block with compute).
4. Connect `vz_mesh_vc` to several engine2 instances (multi-engine), with a mesh-level deadlock test.
5. Element-wise clamp + non-affine LayerNorm (OLMo-1B on the engine).
6. FPGA place & route (needs a board and vendor tools, B1); A8 needs a PDK (B7).
