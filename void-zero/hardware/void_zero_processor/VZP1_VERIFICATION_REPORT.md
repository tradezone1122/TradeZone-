# VZP-1 verification report

Every result carries a label:

| Label | Meaning |
|---|---|
| HDL-SIM | Verilator 5.020 simulation of this RTL |
| FORMAL | Yosys SAT or yosys-smtbmc + z3, with the depth stated |
| SYNTH-EST | Yosys / OpenROAD estimate |

Nothing has run on an FPGA or on silicon. Assertions were not weakened.

## 1. Test suites (all pass at the commit that adds this report)

| Suite | Tests | What it checks | Label |
|---|---|---|---|
| `tests/test_hw_vzp1_engine.py` | 7 | Flip-flop vs SRAM-macro builds of the VZP-1 engine vs the bit-exact model `tools/vz_a5.py`: QMV + SILU, full program memory (64 instructions), QMV pass larger than the reduced bank (err 13), VPUD MV (port-collision state), removed units (err 9 for ATT / ROUTE / COMB / ATTD / TOPKD), host write while running (err 12). Cycles: SRAM build = flip-flop build + 1 per instruction, exactly. | HDL-SIM |
| | (1 of 7) | Engine sequencer properties re-proven for IMEM 0/1 × XU 0/1 (temporal induction, 20 steps) | FORMAL |
| `tests/test_hw_vzp1_link.py` | 6 | Link chip ↔ FPGA endpoint, 3 concurrent masters, clock ratios 10/7.3, 10/23, 15/4 (QW 256) and 10/13.1 (QW 64). Every pin byte is checked by the independent model `tools/vzp1_link_model.py`: 0 data / status / type mismatches. Exactly 4 range / misalignment SLVERR, 2 response-CRC errors, timeout (status 6) + recovery, sequence error (status 0xA) + recovery. CRC-8 self-check. | HDL-SIM |
| | (1 of 6) | Dual-clock FIFO: k-induction depth 12 PROVEN (BMC 14 pass, recorded separately) | FORMAL |
| `tests/test_hw_vzp1_jtag.py` | 4 | TAP + debug module at TCK:clk = 100:10, 10:37, 33:33. IDCODE, IR capture, BYPASS, unknown IR, debug registers, system-bus read / write with autoincrement, sticky bus error and clear, unknown register, op while busy, MBIST pass-through, 200 random TMS walks, TRST in mid-shift. | HDL-SIM |
| | (1 of 4) | TAP properties: BMC 12 + k-induction 12 PROVEN | FORMAL |
| `tests/test_hw_vzp1_soc.py` | 9 | Whole chip core, end to end (section 2) | HDL-SIM |

## 2. End to end (`tests/test_hw_vzp1_soc.py`, results in `results/vzp1_soc_e2e.json`)

**Flow.** Power-on reset → boot ROM:

1. RAM clear (ECC init).
2. Reset cause.
3. Firmware image read from the FPGA memory over the link, checksum, jump.

The firmware (1384 bytes, running from the 4 KiB ECC RAM) then:

1. Takes the engine out of reset.
2. Writes the VZX-H program (DMAD, QMVD, VPU SILU, DMAD, END) and descriptors through the engine registers.
3. Starts the engine. The engine's DMA reads x from the FPGA memory, QMV streams Q4G64 32 × 128 weights over the
   link, the VPU applies SILU, and DMA writes the result back to the FPGA memory.
4. Takes the completion interrupt.
5. Copies the engine memory and a status block to the FPGA memory.

| Test | Result |
|---|---|
| Clock ratios core/link 10/13.7, 10/37, 10/4 ns | Engine memory (80 words) and DMA-written words (32) **bit-exact** vs model. Engine err 0. 5 instructions. 1 interrupt. 0 link errors. UART pin output == debug console. Chip cycles 80,397 / 133,749 / 64,066. Engine cycles 8,850 / 21,786 / 4,533 (with the QMV divider multicycle QDIVW = 4; before it: 80,386 / 133,749 / 64,066 and 8,830 / 21,786 / 4,525). QMV beats 72. |
| Engine error interrupt | ATT (unit not built) → err 9 (model 9), error interrupt, end code `0xA0000009` |
| Boot ROM errors | Bad magic → `0xB0000001`; bad checksum → `0xB0000003` |
| Watchdog | Firmware stops kicking → reset, cause 2, reboot, job bit-exact again |
| Software reset | Key write → reset, cause 8 |
| JTAG | Halt, debug ID, status, link ID / RAM / `DBG_SCRATCH` over the system bus, IDCODE (6 checks); MBIST of both macro groups through JTAG: pass (`0x32`); debugger system reset → cause 4, reboot, job bit-exact |
| MBIST + ECC with faults | Stuck-at in the engine program macro (word 40) and the RAM macro (word 2) → MBIST fail (status `0x280036`, first fail address 40). After the reboot the firmware runs from the faulty RAM word: SECDED corrects it (1 corrected, 0 uncorrectable) and the job stays bit-exact. |
| FPGA prototype build (`fpga/vzp1_fpga_top.sv`) | Same job, LEDs "done, code 0", `link_err` 0, bit-exact. This is a simulation of the FPGA build, not an FPGA run. |

Cycle counts are simulation cycles with a behavioural FPGA memory (random ready, latency 2). They are not
performance claims.

## 3. Formal summary

| Block | Property | Result |
|---|---|---|
| Engine sequencer (4 build options) | Existing `ifdef FORMAL` properties of `rtl/vz_engine2.sv` | PROVEN (induction, 20) |
| QMV unit (`rtl/formal/fv_qmv.ys`, OUTS 4 MW 1 WDW 256) | Existing control / AXI / memory-port properties, plus new S_DIV invariants; DIVW = 0 (original) and DIVW = 4 (VZP-1) | PROVEN (both; `run_formal_a.sh` entry `qmv_unit_outs4_mw1_w256_divw4`) |
| `vzp1_async_fifo` | No loss / duplication, order, full / empty, `wfree` | PROVEN (k-ind 12), BMC 14 |
| `vzp1_jtag` TAP | 5 × TMS=1 → TLR, TLR → IDCODE, capture-IR, update-IR, request ↔ run | PROVEN (k-ind 12), BMC 12 |
| `vz_sram_1p` (earlier phase) | Macro wrapper equivalence | `results/formal_sram_1p.txt` |
| `vz_ecc_secded` (existing) | All words, all 1- and 2-bit errors | PROVEN (`rtl/formal/fv_ecc.ys`) |

## 4. Regression of the existing suites

| Suite | Result |
|---|---|
| `test_rtl_a5`, `test_rtl_qmv_mx`, `test_rtl_qmv_bf16`, `test_rtl_dma_w`, `test_rtl_mbist`, `test_rtl`, `test_hw_qmv_sram` (21 min) | 35 passed, 1 failed, 3 errors |
| After the QMV divider multicycle change (`vz_qmv_unit` DIVW, default 0): `test_rtl_a5` (5.5 min), `test_hw_vzp1_soc` + `test_hw_vzp1_engine` (74 s) | 9 passed; 16 passed |

- **Failure.** `TestEngine2::test_errors` case "illegal op 10" had been stale since commit `035f7e9`, which made op 10
  TOPKD. The case now uses op 11, the first op that is still illegal. Same assertion, same expected error 9.
- **Errors.** The 3 `test_rtl_dma_w` errors inherit that case. A rerun of the affected tests passes
  (`test_errors`, `TestQmvWideMeta`, the `test_rtl_dma_w` cases).
- **Transient.** One Verilator build failure happened while a whole-chip synthesis ran in parallel (memory and disk
  pressure). It passed when rebuilt alone.

## 5. Gaps (not verified)

- Timer compare interrupt: implemented, no test.
- ECC uncorrectable path at chip level: tested only in the ECC codec proof, not with the RAM wrapper in the chip.
- UART receive: implemented; the tests drive `rxd` idle only.
- `vz_sysctl` throttling: the temperature input is tied to 0 (no sensor IP).
- Gate-level simulation: not done.
- Equivalence of the synthesised netlist vs RTL: not done.
- Pads, IO timing, board signal integrity: not done.
- FPGA hardware run: not done (no board or tools).
