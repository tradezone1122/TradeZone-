# VOID ZERO — Hardware Readiness

**Bottom line:** VOID ZERO's hardware exists as RTL that is simulated (HDL-SIM), partly formally proved (FORMAL) and
resource-estimated (SYNTH-EST). **Nothing has run on an FPGA or as an ASIC**, there is no timing report, and no clock
frequency, power or hardware throughput is claimed. Details per tier: `docs/REPORT_FPGA_READINESS.md`,
`docs/REPORT_ASIC_READINESS.md`, `docs/REPORT_FORMAL_VERIFICATION.md` (all kept; this file is the summary).

## 1. Readiness level per tier

Scale used here: **0** none · **1** designed on paper · **2** built, unit-tested · **3** integrated and tested end to
end in that tier · **4** verified against an independent reference with documented limits · **5** demonstrated on
the real target.

| Tier | Level | What is true | What is missing |
|---|---|---|---|
| CPU (C runtime, measured) | **4** | full OLMoE-1B-7B, OLMo, Qwen2.5-0.5B run from VOID LANG; outputs compared with reference implementations | — (performance numbers are this VM's) |
| ARCH-SIM | **3** | cycle / bandwidth simulator calibrated from measured kernels; expert-parallel and multi-device models | not validated against hardware (none exists) |
| HDL-SIM | **4** | engine2 runs one OLMoE layer generated from VOID LANG, bit-exact vs the device model, rel ≈ 1e-7 vs the CPU runtime, under AXI latency up to 100 cycles; units tested exhaustively or randomly | full model (embedding, 16 layers, LM head) not run on the engine; one tile only |
| FORMAL | **3** | k-induction proofs for the sequencer, DMA (2 units), VPU control, lanes (compositional), mesh routers, VC router, MX lane (results: `docs/VOID_ZERO_FINAL_REGRESSION.md` §3) | datapath arithmetic of whole units, top-k queue, whole-mesh liveness |
| SYNTH-EST | **2** | Yosys `synth_xilinx -family xcup` cell counts of the units (small parameters where needed) | vendor synthesis, P&R, timing, power — **B1** |
| FPGA | **0–1** | board-level tile top (`vz_axi_tile`), flow templates, MOCK backend | board, tools, wrapper for engine2, memory controller — **B1, B2** |
| ASIC | **0–1** | SRAM inventory, reset / clock audit, UPF sketch (unverified) | PDK, SRAM compiler, DFT / scan, BIST, UPF, CDC / STA sign-off — **B7** |

## 2. Resource estimates (SYNTH-EST, no timing; `results/a_items/synth_summary.json`)

| Unit | Parameters | LUT | FF | DSP | BRAM36 eq. |
|---|---|---|---|---|---|
| `vz_qmv_unit` | LANES 2, BANK_AW 8 | 58,794 | 6,510 | 33 | 10 |
| `vz_vpu_simd` | L 2, AW 8 | 12,167 | 2,302 | 16 | 0 |
| `vz_mx_lane` (new, A7) | one 64-element lane, 2 MX blocks | 9,962 | 478 | 0 | 0 |
| `vz_mesh_router_vc` | 2 VCs, router (1,1) of 3×3 | 7,681 | 2,672 | 0 | 0 |
| `vz_dma_mo` | 4 outstanding | 448 | 360 | 0 | 0 |
| `vz_fmul_pipe` | 3 stages | 182 | 181 | 2 | 0 |
| `vz_fmt_dec` | combinational | 151 | 0 | 0 | 0 |
| `vz_qmv_unit` (2026-12-04) | LANES 2, BANK_AW 8, **WDW 512, MW 8, OUTS 8** | 68,506 | 24,245 | 33 | 1 |
| `vz_vpu_simd` (2026-12-04) | L 2, AW 8, **FP 1** | 12,623 | 2,665 | 20 | 0 |
| `vz_moe` (2026-12-04) | MAXE 1024, FSIG 0 | 2,796 | 2,000 | 0 | 0 |
| `vz_moe` (2026-12-04) | MAXE 1024, **FSIG 1** | 16,435 | 6,257 | 31 | 0 |

**Cost of this phase's options (estimates, reported as measured by Yosys):** the 512-bit / 8-meta QMV build adds
≈ 9.7 K LUT and ≈ 17.7 K FF; at this small test size Yosys maps the eight 256-entry meta sub-banks to registers /
LUTRAM instead of BRAM (BRAM 10 → 1), so the FF figure is an artefact of `BANK_AW 8` and will differ at the real size.
`FP 1` adds 456 LUT, 363 FF and 4 DSP at 2 lanes. The fused-sigmoid pipeline (`FSIG 1`, 42 stages each with its own
microcode ALU) is **the most expensive option: ≈ +13.6 K LUT, +4.3 K FF, +31 DSP** — it buys A3 (3,867 → 1,050 routing
cycles) and is only worth its area for many-expert routers (Kimi-class E = 896); for OLMoE (E = 64) the default
`FSIG 0` is enough. No timing for any of them (no P&R, B1).

The MX lane is multiplier-free (bit planes) like the Q4 lane; its LUT count is that of five 32-input masked adder
trees per half. These counts choose a board class, nothing more.

## 3. Performance bottlenecks (measured in HDL-SIM; updated 2026-12-04)

### 3.1 QMV weight streaming — before / after
**Before (previous session):** in the OLMoE layer the QMV unit took ≈ 97 % of the cycles (2,394,800 of 2,452,255
at position 2); its 256-bit AXI port delivered 0.49 beats/cycle (15.7 B/cycle). Causes found in the RTL: (1) meta
arrives 8 entries per beat but the tile wrote one entry per cycle, so the port idled 7/8 of the meta phase; (2) a beat
buffer could only accept a new beat one cycle after it drained (a bubble per beat); (3) at higher memory latency,
4 outstanding bursts do not cover the round trip.

**After (this phase; all build parameters, default off, bit-exact vs the device model in every row):**
one Qwen2.5-0.5B token (position 0, 24 layers + LM head, 277,853,184 weight bytes):

| build | AXI latency (testbench) | cycles / token | QMV cycles | QMV weight B / cycle | change |
|---|---|---|---|---|---|
| default (256-bit, 1 meta / write, 4 outstanding) | 0 | 18,226,843 | 17,722,896 | 15.7 | before |
| `QMW 8` (8 meta entries per tile write) | 0 | 11,810,139 | — | 24.6 | cause (1) |
| `QWDW 512` + `QMW 8` + same-cycle refill | 0 | 6,986,909 | 6,482,962 | 42.9 | causes (1)+(2), 2.61× |
| `QWDW 512` + `QMW 8` | 100 | 10,288,333 | 9,783,584 | 28.4 | latency exposes cause (3) |
| `QWDW 512` + `QMW 8` + `QOUTS 8` | 100 | 7,048,711 | 6,543,962 | 42.5 | cause (3), 2.59× vs default |

Unit level (`tests/test_rtl_a5.py TestQmvWideMeta`, qmv cycles of the same job): 27,592 (1, 256) → 22,077 (8, 256) →
19,211 (8, 512); (1, 512) 24,017. The first 512-bit version measured only 22,791 → 22,444 because of the refill
bubble; fixing it gave 19,211 (reported, not hidden).

**What remains in the QMV path:** QMV is still ≈ 93 % of a token. The weight bytes are fixed by the model
(Q4), so further gains need more bytes per cycle (wider port / several QMV units on several memory channels, i.e. the
multi-engine item R7) or compute/fetch overlap across passes (tile double buffering, not built). The 42.9 B/cycle is
against a testbench memory model that answers every beat without stalls after the latency; real DRAM / HBM behaviour
is not measured (B1).

### 3.2 Attention with K/V streamed (A2)
One OLMoE head, n = 1024: 285,390 cycles, of which **262,176 (92 %) are DMA** of K/V chunks over the 32-bit general
DMA port (`vz_dma_mo`); VPU 21,599. At testbench latency 100 (n = 1000): 495,532 cycles, DMA 472,768. The next
bottleneck after QMV is therefore the **general DMA width** (32-bit local port): the A4 widening was done on the QMV
weight port only.

### 3.3 MoE routing (A3)
Kimi geometry (E 896, k 16): 3,867 → 1,050 cycles with the fused sigmoid pipeline — no longer a bottleneck.

## 4. What the hardware path needs next, in order

1. Here, without hardware: a 256-bit general DMA port (§3.2), R1 after decision D2, the multi-engine top on
   `vz_mesh_vc` (R7), a formal proof of the QMV unit (R12), an engine2 board wrapper written against the AXI ports.
2. **B1 / B2:** a board and vendor tools → wrapper for engine2 (AXI-Lite control, DDR / HBM controller for the
   external weight image), P&R, timing at a stated clock, the E2E test on the board compared bit-exactly with HDL-SIM.
3. **B5:** power measurement on that board.
4. **B7:** ASIC resources for anything beyond the readiness inventory.
